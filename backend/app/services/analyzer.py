"""Main analysis orchestrator service."""
import asyncio
import logging
from datetime import datetime
from typing import Optional, List, Dict, Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from pydantic import ValidationError

from app.models import Conversation, Insight, AnalysisJob
from app.schemas import InsightCreate, LLMInsightResponse
from app.services.llm_client import LLMClient
from app.services.grok_client import GrokClient
from app.services.gemini_client import GeminiClient
from app.services.prompts import get_prompt
from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class ConversationAnalyzer:
    """Orchestrates conversation analysis using LLM clients."""

    def __init__(
        self,
        grok_client: Optional[GrokClient] = None,
        gemini_client: Optional[GeminiClient] = None,
    ):
        """
        Initialize analyzer with LLM clients.

        Args:
            grok_client: Grok API client
            gemini_client: Gemini API client (for ensemble/judge)
        """
        self.grok_client = grok_client
        self.gemini_client = gemini_client

    async def analyze_conversation(
        self,
        conversation: Conversation,
        prompt_version: str = "zero_shot",
        model: str = "grok",
    ) -> Optional[LLMInsightResponse]:
        """
        Analyze a single conversation.

        Args:
            conversation: Conversation to analyze
            prompt_version: Prompt version to use
            model: Model to use ("grok", "gemini", "ensemble")

        Returns:
            Validated insight response or None if analysis fails
        """
        # Get appropriate prompt
        system_prompt, user_prompt = get_prompt(
            prompt_version=prompt_version,
            text=conversation.text,
            author_id=conversation.author_id,
            is_inbound=conversation.inbound,
            timestamp=conversation.created_at.isoformat() if conversation.created_at else "",
        )

        try:
            if model == "ensemble":
                return await self._ensemble_analyze(system_prompt, user_prompt)
            elif model == "gemini":
                if not self.gemini_client:
                    raise ValueError("Gemini client not initialized")
                raw_response = await self.gemini_client.analyze(system_prompt, user_prompt)
            else:  # grok
                if not self.grok_client:
                    raise ValueError("Grok client not initialized")
                raw_response = await self.grok_client.analyze(system_prompt, user_prompt)

            # Validate response
            return LLMClient.validate_insight_response(raw_response)

        except ValidationError as e:
            logger.error(f"Validation error for conversation {conversation.id}: {e}")
            return None
        except Exception as e:
            logger.error(f"Analysis error for conversation {conversation.id}: {e}")
            return None

    async def _ensemble_analyze(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> Optional[LLMInsightResponse]:
        """
        Perform ensemble analysis using both Grok and Gemini.

        Averages sentiment scores and merges other fields.
        """
        if not self.grok_client or not self.gemini_client:
            raise ValueError("Both Grok and Gemini clients required for ensemble")

        # Run both analyses in parallel
        grok_task = self.grok_client.analyze(system_prompt, user_prompt)
        gemini_task = self.gemini_client.analyze(system_prompt, user_prompt)

        results = await asyncio.gather(grok_task, gemini_task, return_exceptions=True)

        valid_results = []
        for result in results:
            if isinstance(result, Exception):
                logger.warning(f"Ensemble member failed: {result}")
                continue
            try:
                valid_results.append(LLMClient.validate_insight_response(result))
            except ValidationError:
                continue

        if not valid_results:
            return None

        if len(valid_results) == 1:
            return valid_results[0]

        # Merge results
        return self._merge_insights(valid_results)

    def _merge_insights(self, insights: List[LLMInsightResponse]) -> LLMInsightResponse:
        """Merge multiple insight responses into one."""
        # Average sentiment
        avg_sentiment = sum(i.sentiment_score for i in insights) / len(insights)

        # Union of clusters, gaps, trends
        all_clusters = set()
        all_gaps = set()
        all_trends = set()

        for insight in insights:
            all_clusters.update(insight.clusters)
            all_gaps.update(insight.knowledge_gaps)
            all_trends.update(insight.trends)

        # Average confidence
        avg_confidence = sum(i.confidence for i in insights) / len(insights)

        # Combine reasoning
        combined_reasoning = " | ".join(i.reasoning for i in insights if i.reasoning)

        return LLMInsightResponse(
            sentiment_score=avg_sentiment,
            clusters=list(all_clusters),
            knowledge_gaps=list(all_gaps),
            trends=list(all_trends),
            confidence=avg_confidence,
            reasoning=f"Ensemble ({len(insights)} models): {combined_reasoning}",
        )

    async def save_insight(
        self,
        session: AsyncSession,
        conversation_id: int,
        insight: LLMInsightResponse,
        model_used: str,
        prompt_version: str,
        raw_response: Optional[str] = None,
    ) -> Insight:
        """Save insight to database."""
        db_insight = Insight(
            conversation_id=conversation_id,
            sentiment_score=insight.sentiment_score,
            clusters=insight.clusters,
            knowledge_gaps=insight.knowledge_gaps,
            trends=insight.trends,
            confidence=insight.confidence,
            reasoning=insight.reasoning,
            model_used=model_used,
            prompt_version=prompt_version,
            raw_response=raw_response,
        )

        session.add(db_insight)
        await session.flush()

        return db_insight


async def analyze_conversations_batch(
    session: AsyncSession,
    conversations: List[Conversation],
    model: str = "grok",
    prompt_version: str = "zero_shot",
    concurrency: int = 5,
) -> Dict[str, Any]:
    """
    Analyze a batch of conversations with controlled concurrency.

    Args:
        session: Database session
        conversations: List of conversations to analyze
        model: Model to use
        prompt_version: Prompt version to use
        concurrency: Maximum concurrent API calls

    Returns:
        Statistics about the batch processing
    """
    stats = {
        "total": len(conversations),
        "successful": 0,
        "failed": 0,
        "errors": [],
    }

    # Initialize clients
    grok_client = GrokClient() if model in ["grok", "ensemble"] else None
    gemini_client = GeminiClient() if model in ["gemini", "ensemble"] else None

    analyzer = ConversationAnalyzer(grok_client, gemini_client)

    # Create semaphore for concurrency control
    semaphore = asyncio.Semaphore(concurrency)

    async def analyze_one(conversation: Conversation):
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
                stats["errors"].append({"conversation_id": conversation.id, "error": str(e)})
                return False

    # Process all conversations
    results = await asyncio.gather(
        *[analyze_one(conv) for conv in conversations],
        return_exceptions=True,
    )

    for result in results:
        if result is True:
            stats["successful"] += 1
        else:
            stats["failed"] += 1

    await session.commit()

    # Cleanup clients
    if grok_client:
        await grok_client.close()
    if gemini_client:
        await gemini_client.close()

    return stats


async def create_analysis_job(
    session: AsyncSession,
    total_conversations: int,
    model_used: str,
    prompt_version: str,
) -> AnalysisJob:
    """Create a new analysis job record."""
    job = AnalysisJob(
        status="pending",
        total_conversations=total_conversations,
        model_used=model_used,
        prompt_version=prompt_version,
    )
    session.add(job)
    await session.flush()
    return job


async def update_job_progress(
    session: AsyncSession,
    job_id: int,
    processed: int,
    failed: int,
    status: Optional[str] = None,
    error_message: Optional[str] = None,
) -> None:
    """Update analysis job progress."""
    update_data = {
        "processed_conversations": processed,
        "failed_conversations": failed,
    }

    if status:
        update_data["status"] = status
        if status == "running" and "started_at" not in update_data:
            update_data["started_at"] = datetime.utcnow()
        elif status in ["completed", "failed"]:
            update_data["completed_at"] = datetime.utcnow()

    if error_message:
        update_data["error_message"] = error_message

    await session.execute(
        update(AnalysisJob).where(AnalysisJob.id == job_id).values(**update_data)
    )
    await session.flush()
