"""CSV data ingestion service."""
import csv
from datetime import datetime
from pathlib import Path
from typing import Optional, List, AsyncGenerator
import logging

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.dialects.sqlite import insert

from app.models import Conversation
from app.schemas import ConversationCreate
from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


def parse_datetime(date_str: str) -> datetime:
    """Parse Twitter datetime format."""
    # Format: "Wed Oct 11 06:55:44 +0000 2017"
    try:
        return datetime.strptime(date_str, "%a %b %d %H:%M:%S %z %Y")
    except ValueError:
        # Fallback for different formats
        try:
            return datetime.strptime(date_str, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return datetime.utcnow()


def parse_bool(value: str) -> bool:
    """Parse boolean string."""
    return value.lower() == "true"


async def count_conversations(session: AsyncSession) -> int:
    """Count total conversations in database."""
    result = await session.execute(select(func.count(Conversation.id)))
    return result.scalar() or 0


async def get_conversation_by_tweet_id(
    session: AsyncSession, tweet_id: str
) -> Optional[Conversation]:
    """Get conversation by tweet ID."""
    result = await session.execute(
        select(Conversation).where(Conversation.tweet_id == tweet_id)
    )
    return result.scalar_one_or_none()


def read_csv_rows(
    file_path: Path, max_rows: Optional[int] = None
) -> AsyncGenerator[dict, None]:
    """Read CSV file rows as dictionaries."""
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if max_rows and i >= max_rows:
                break
            yield row


async def ingest_csv(
    session: AsyncSession,
    file_path: str,
    max_conversations: Optional[int] = None,
    batch_size: int = 100,
) -> dict:
    """
    Ingest conversations from CSV file into database.

    Args:
        session: Database session
        file_path: Path to CSV file
        max_conversations: Maximum number of conversations to ingest
        batch_size: Number of records to insert at a time

    Returns:
        Dictionary with ingestion statistics
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {file_path}")

    stats = {
        "total_rows": 0,
        "inserted": 0,
        "skipped": 0,
        "errors": 0,
    }

    batch = []
    max_rows = max_conversations or settings.max_conversations

    logger.info(f"Starting CSV ingestion from {file_path}, max rows: {max_rows}")

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            if stats["total_rows"] >= max_rows:
                break

            stats["total_rows"] += 1

            try:
                conversation_data = {
                    "tweet_id": str(row["tweet_id"]),
                    "author_id": str(row["author_id"]),
                    "inbound": parse_bool(row["inbound"]),
                    "created_at": parse_datetime(row["created_at"]),
                    "text": row["text"],
                    "response_tweet_id": row.get("response_tweet_id") or None,
                    "in_response_to_tweet_id": row.get("in_response_to_tweet_id") or None,
                }

                batch.append(conversation_data)

                if len(batch) >= batch_size:
                    inserted = await _insert_batch(session, batch)
                    stats["inserted"] += inserted
                    stats["skipped"] += len(batch) - inserted
                    batch = []

            except Exception as e:
                logger.error(f"Error processing row {stats['total_rows']}: {e}")
                stats["errors"] += 1

    # Insert remaining batch
    if batch:
        inserted = await _insert_batch(session, batch)
        stats["inserted"] += inserted
        stats["skipped"] += len(batch) - inserted

    await session.commit()

    logger.info(
        f"Ingestion complete: {stats['inserted']} inserted, "
        f"{stats['skipped']} skipped, {stats['errors']} errors"
    )

    return stats


async def _insert_batch(session: AsyncSession, batch: List[dict]) -> int:
    """Insert batch of conversations, ignoring duplicates."""
    if not batch:
        return 0

    # Use INSERT OR IGNORE for SQLite
    stmt = insert(Conversation).values(batch)
    stmt = stmt.on_conflict_do_nothing(index_elements=["tweet_id"])

    result = await session.execute(stmt)
    await session.flush()

    return result.rowcount or 0


async def compute_thread_ids(session: AsyncSession) -> int:
    """
    Compute thread IDs for conversations based on reply chains.

    A thread is defined as all tweets connected by in_response_to_tweet_id.
    The thread_id is the tweet_id of the root tweet (first in chain).

    Returns:
        Number of conversations updated with thread IDs
    """
    # Get all conversations without thread_id
    result = await session.execute(
        select(Conversation).where(Conversation.thread_id.is_(None))
    )
    conversations = result.scalars().all()

    # Build a mapping of tweet_id -> conversation
    tweet_map = {c.tweet_id: c for c in conversations}

    # Also get existing conversations with thread_ids for reference
    result = await session.execute(
        select(Conversation).where(Conversation.thread_id.isnot(None))
    )
    for c in result.scalars().all():
        tweet_map[c.tweet_id] = c

    updated = 0

    for conv in conversations:
        if conv.thread_id:
            continue

        # Find root of thread by following in_response_to_tweet_id chain
        current = conv
        visited = set()

        while current.in_response_to_tweet_id and current.in_response_to_tweet_id not in visited:
            visited.add(current.tweet_id)
            parent_id = current.in_response_to_tweet_id

            if parent_id in tweet_map:
                current = tweet_map[parent_id]
            else:
                # Parent not in database, use current as root
                break

        # Set thread_id to the root tweet_id
        root_id = current.tweet_id
        conv.thread_id = root_id
        updated += 1

    await session.commit()
    logger.info(f"Updated {updated} conversations with thread IDs")

    return updated


async def get_conversations_for_analysis(
    session: AsyncSession,
    limit: int = 100,
    offset: int = 0,
    only_inbound: bool = True,
) -> List[Conversation]:
    """
    Get conversations for analysis.

    Args:
        session: Database session
        limit: Maximum number of conversations to return
        offset: Offset for pagination
        only_inbound: If True, only return inbound (customer) messages

    Returns:
        List of Conversation objects
    """
    query = select(Conversation)

    if only_inbound:
        query = query.where(Conversation.inbound == True)

    query = query.order_by(Conversation.created_at.desc()).offset(offset).limit(limit)

    result = await session.execute(query)
    return result.scalars().all()
