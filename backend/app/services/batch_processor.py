"""Asynchronous batch processing service."""
import asyncio
import logging
from datetime import datetime
from typing import Optional, List, Callable, Any

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Conversation, Insight, AnalysisJob
from app.services.analyzer import (
    ConversationAnalyzer,
    create_analysis_job,
    update_job_progress,
)
from app.services.grok_client import GrokClient
from app.services.gemini_client import GeminiClient
from app.database import get_session_context
from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class BatchProcessor:
    """Handles batch processing of conversation analysis."""

    def __init__(
        self,
        batch_size: int = 10,
        concurrency: int = 5,
        delay_between_batches: float = 1.0,
    ):
        """
        Initialize batch processor.

        Args:
            batch_size: Number of conversations per batch
            concurrency: Max concurrent API calls within a batch
            delay_between_batches: Seconds to wait between batches (rate limiting)
        """
        self.batch_size = batch_size
        self.concurrency = concurrency
        self.delay_between_batches = delay_between_batches

    async def process_all(
        self,
        model: str = "grok",
        prompt_version: str = "zero_shot",
        only_unanalyzed: bool = True,
        conversation_ids: Optional[List[int]] = None,
        progress_callback: Optional[Callable[[int, int], Any]] = None,
    ) -> dict:
        """
        Process all conversations (or subset) in batches.

        Args:
            model: Model to use for analysis
            prompt_version: Prompt version to use
            only_unanalyzed: If True, skip already analyzed conversations
            conversation_ids: Optional list of specific conversation IDs to process
            progress_callback: Optional callback for progress updates

        Returns:
            Processing statistics
        """
        async with get_session_context() as session:
            # Build query
            query = select(Conversation)

            if conversation_ids:
                query = query.where(Conversation.id.in_(conversation_ids))

            if only_unanalyzed:
                # Get IDs of already analyzed conversations for this model/prompt
                analyzed_subquery = (
                    select(Insight.conversation_id)
                    .where(Insight.model_used == model)
                    .where(Insight.prompt_version == prompt_version)
                    .distinct()
                )
                query = query.where(Conversation.id.notin_(analyzed_subquery))

            # Only process inbound (customer) messages by default
            query = query.where(Conversation.inbound == True)

            # Count total
            count_query = select(func.count()).select_from(query.subquery())
            total_result = await session.execute(count_query)
            total = total_result.scalar() or 0

            if total == 0:
                logger.info("No conversations to process")
                return {"total": 0, "processed": 0, "failed": 0}

            # Create job record
            job = await create_analysis_job(
                session, total, model, prompt_version
            )
            await session.commit()

            logger.info(f"Starting batch processing: {total} conversations, job_id={job.id}")

            # Update job status to running
            await update_job_progress(session, job.id, 0, 0, status="running")
            await session.commit()

            # Initialize stats
            stats = {
                "job_id": job.id,
                "total": total,
                "processed": 0,
                "failed": 0,
                "batches": 0,
            }

            # Initialize clients
            grok_client = GrokClient() if model in ["grok", "ensemble"] else None
            gemini_client = GeminiClient() if model in ["gemini", "ensemble"] else None
            analyzer = ConversationAnalyzer(grok_client, gemini_client)

            try:
                # Process in batches
                offset = 0
                while offset < total:
                    # Fetch batch
                    batch_query = query.offset(offset).limit(self.batch_size)
                    result = await session.execute(batch_query)
                    conversations = result.scalars().all()

                    if not conversations:
                        break

                    # Process batch
                    batch_stats = await self._process_batch(
                        session, analyzer, conversations, model, prompt_version
                    )

                    stats["processed"] += batch_stats["successful"]
                    stats["failed"] += batch_stats["failed"]
                    stats["batches"] += 1

                    # Update job progress
                    await update_job_progress(
                        session,
                        job.id,
                        stats["processed"],
                        stats["failed"],
                    )
                    await session.commit()

                    # Progress callback
                    if progress_callback:
                        await progress_callback(stats["processed"], total)

                    logger.info(
                        f"Batch {stats['batches']} complete: "
                        f"{stats['processed']}/{total} processed, {stats['failed']} failed"
                    )

                    offset += self.batch_size

                    # Rate limiting delay
                    if offset < total:
                        await asyncio.sleep(self.delay_between_batches)

                # Mark job as completed
                await update_job_progress(
                    session, job.id, stats["processed"], stats["failed"], status="completed"
                )
                await session.commit()

            except Exception as e:
                logger.error(f"Batch processing error: {e}")
                await update_job_progress(
                    session,
                    job.id,
                    stats["processed"],
                    stats["failed"],
                    status="failed",
                    error_message=str(e),
                )
                await session.commit()
                raise

            finally:
                # Cleanup clients
                if grok_client:
                    await grok_client.close()
                if gemini_client:
                    await gemini_client.close()

            return stats

    async def _process_batch(
        self,
        session: AsyncSession,
        analyzer: ConversationAnalyzer,
        conversations: List[Conversation],
        model: str,
        prompt_version: str,
    ) -> dict:
        """Process a single batch of conversations."""
        stats = {"successful": 0, "failed": 0}

        semaphore = asyncio.Semaphore(self.concurrency)

        async def analyze_one(conversation: Conversation) -> bool:
            async with semaphore:
                try:
                    insight = await analyzer.analyze_conversation(
                        conversation,
                        prompt_version=prompt_version,
                        model=model,
                    )

                    if insight:
                        await analyzer.save_insight(
                            session,
                            conversation.id,
                            insight,
                            model_used=model,
                            prompt_version=prompt_version,
                        )
                        return True
                    return False

                except Exception as e:
                    logger.error(f"Error analyzing conversation {conversation.id}: {e}")
                    return False

        results = await asyncio.gather(
            *[analyze_one(conv) for conv in conversations],
            return_exceptions=True,
        )

        for result in results:
            if result is True:
                stats["successful"] += 1
            else:
                stats["failed"] += 1

        return stats


async def get_job_status(session: AsyncSession, job_id: int) -> Optional[AnalysisJob]:
    """Get analysis job status."""
    result = await session.execute(
        select(AnalysisJob).where(AnalysisJob.id == job_id)
    )
    return result.scalar_one_or_none()


async def list_jobs(
    session: AsyncSession,
    limit: int = 10,
    offset: int = 0,
) -> List[AnalysisJob]:
    """List analysis jobs."""
    result = await session.execute(
        select(AnalysisJob)
        .order_by(AnalysisJob.created_at.desc())
        .offset(offset)
        .limit(limit)
    )
    return result.scalars().all()
