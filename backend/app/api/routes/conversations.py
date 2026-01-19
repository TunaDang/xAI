"""API routes for conversations."""
from typing import Optional, List
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, BackgroundTasks
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.database import get_session
from app.models import Conversation, Insight
from app.schemas import (
    ConversationResponse,
    ConversationWithInsights,
)
from app.services.ingestion import ingest_csv, count_conversations, compute_thread_ids
from app.config import get_settings

router = APIRouter(prefix="/conversations", tags=["conversations"])
settings = get_settings()


@router.get("/", response_model=List[ConversationResponse])
async def list_conversations(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    inbound_only: bool = Query(False, description="Filter to only customer messages"),
    author_id: Optional[str] = Query(None, description="Filter by author ID"),
    session: AsyncSession = Depends(get_session),
):
    """List conversations with pagination."""
    query = select(Conversation)

    if inbound_only:
        query = query.where(Conversation.inbound == True)

    if author_id:
        query = query.where(Conversation.author_id == author_id)

    query = query.order_by(Conversation.created_at.desc()).offset(skip).limit(limit)

    result = await session.execute(query)
    return result.scalars().all()


@router.get("/count")
async def get_conversation_count(
    inbound_only: bool = Query(False),
    session: AsyncSession = Depends(get_session),
):
    """Get total conversation count."""
    query = select(func.count(Conversation.id))

    if inbound_only:
        query = query.where(Conversation.inbound == True)

    result = await session.execute(query)
    count = result.scalar() or 0

    return {"count": count}


@router.get("/{conversation_id}", response_model=ConversationWithInsights)
async def get_conversation(
    conversation_id: int,
    session: AsyncSession = Depends(get_session),
):
    """Get a single conversation with its insights."""
    query = (
        select(Conversation)
        .options(selectinload(Conversation.insights))
        .where(Conversation.id == conversation_id)
    )

    result = await session.execute(query)
    conversation = result.scalar_one_or_none()

    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation not found")

    return conversation


@router.post("/ingest")
async def ingest_data(
    background_tasks: BackgroundTasks,
    file_name: str = Query("twcs.csv", description="CSV file name in data folder"),
    max_conversations: int = Query(1000, ge=1, le=10000),
    session: AsyncSession = Depends(get_session),
):
    """
    Ingest conversations from CSV file.

    This runs in the background for large files.
    """
    file_path = Path(settings.data_path) / file_name

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"File not found: {file_name}. Available in data folder."
        )

    # Run ingestion
    stats = await ingest_csv(
        session,
        str(file_path),
        max_conversations=max_conversations,
    )

    # Compute thread IDs in background
    background_tasks.add_task(compute_thread_ids_background, session)

    return {
        "status": "completed",
        "file": file_name,
        "stats": stats,
    }


async def compute_thread_ids_background(session: AsyncSession):
    """Background task to compute thread IDs."""
    try:
        await compute_thread_ids(session)
    except Exception as e:
        print(f"Error computing thread IDs: {e}")


@router.get("/threads/{thread_id}", response_model=List[ConversationResponse])
async def get_thread(
    thread_id: str,
    session: AsyncSession = Depends(get_session),
):
    """Get all conversations in a thread."""
    query = (
        select(Conversation)
        .where(Conversation.thread_id == thread_id)
        .order_by(Conversation.created_at.asc())
    )

    result = await session.execute(query)
    conversations = result.scalars().all()

    if not conversations:
        raise HTTPException(status_code=404, detail="Thread not found")

    return conversations


@router.get("/author/{author_id}", response_model=List[ConversationResponse])
async def get_by_author(
    author_id: str,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    session: AsyncSession = Depends(get_session),
):
    """Get all conversations by an author."""
    query = (
        select(Conversation)
        .where(Conversation.author_id == author_id)
        .order_by(Conversation.created_at.desc())
        .offset(skip)
        .limit(limit)
    )

    result = await session.execute(query)
    return result.scalars().all()
