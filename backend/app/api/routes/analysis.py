"""API routes for analysis and insights."""
from typing import Optional, List
from datetime import datetime, timedelta
from collections import defaultdict

from fastapi import APIRouter, Depends, HTTPException, Query, BackgroundTasks
from sqlalchemy import select, func, and_
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_session
from app.models import Conversation, Insight, AnalysisJob
from app.schemas import (
    InsightResponse,
    AnalysisJobCreate,
    AnalysisJobResponse,
    DashboardSummary,
    ClusterSummary,
    TrendSummary,
    KnowledgeGapSummary,
)
from app.services.batch_processor import BatchProcessor, get_job_status, list_jobs
from app.services.analyzer import analyze_conversations_batch
from app.config import get_settings

router = APIRouter(prefix="/analysis", tags=["analysis"])
settings = get_settings()


@router.post("/jobs", response_model=AnalysisJobResponse)
async def create_analysis_job(
    job_request: AnalysisJobCreate,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
):
    """
    Create a new analysis job to process conversations.

    The job runs in the background and can be monitored via GET /jobs/{id}.
    """
    # Count conversations to process
    query = select(func.count(Conversation.id)).where(Conversation.inbound == True)

    if job_request.conversation_ids:
        query = query.where(Conversation.id.in_(job_request.conversation_ids))

    result = await session.execute(query)
    total = result.scalar() or 0

    if total == 0:
        raise HTTPException(status_code=400, detail="No conversations to analyze")

    # Create job record
    job = AnalysisJob(
        status="pending",
        total_conversations=total,
        model_used=job_request.model_used,
        prompt_version=job_request.prompt_version,
    )
    session.add(job)
    await session.commit()
    await session.refresh(job)

    # Start background processing
    background_tasks.add_task(
        run_analysis_background,
        job.id,
        job_request.model_used,
        job_request.prompt_version,
        job_request.conversation_ids,
    )

    return job


async def run_analysis_background(
    job_id: int,
    model: str,
    prompt_version: str,
    conversation_ids: Optional[List[int]] = None,
):
    """Background task to run analysis."""
    processor = BatchProcessor(
        batch_size=settings.batch_size,
        concurrency=5,
        delay_between_batches=1.0,
    )

    try:
        await processor.process_all(
            model=model,
            prompt_version=prompt_version,
            conversation_ids=conversation_ids,
        )
    except Exception as e:
        print(f"Analysis job {job_id} failed: {e}")


@router.get("/jobs", response_model=List[AnalysisJobResponse])
async def list_analysis_jobs(
    skip: int = Query(0, ge=0),
    limit: int = Query(10, ge=1, le=100),
    session: AsyncSession = Depends(get_session),
):
    """List analysis jobs."""
    jobs = await list_jobs(session, limit=limit, offset=skip)
    return jobs


@router.get("/jobs/{job_id}", response_model=AnalysisJobResponse)
async def get_analysis_job(
    job_id: int,
    session: AsyncSession = Depends(get_session),
):
    """Get analysis job status."""
    job = await get_job_status(session, job_id)

    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    return job


@router.get("/insights", response_model=List[InsightResponse])
async def list_insights(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    model_used: Optional[str] = Query(None),
    prompt_version: Optional[str] = Query(None),
    min_sentiment: Optional[float] = Query(None, ge=-1.0, le=1.0),
    max_sentiment: Optional[float] = Query(None, ge=-1.0, le=1.0),
    session: AsyncSession = Depends(get_session),
):
    """List insights with filtering."""
    query = select(Insight)

    if model_used:
        query = query.where(Insight.model_used == model_used)

    if prompt_version:
        query = query.where(Insight.prompt_version == prompt_version)

    if min_sentiment is not None:
        query = query.where(Insight.sentiment_score >= min_sentiment)

    if max_sentiment is not None:
        query = query.where(Insight.sentiment_score <= max_sentiment)

    query = query.order_by(Insight.created_at.desc()).offset(skip).limit(limit)

    result = await session.execute(query)
    return result.scalars().all()


@router.get("/insights/{insight_id}", response_model=InsightResponse)
async def get_insight(
    insight_id: int,
    session: AsyncSession = Depends(get_session),
):
    """Get a single insight."""
    result = await session.execute(
        select(Insight).where(Insight.id == insight_id)
    )
    insight = result.scalar_one_or_none()

    if not insight:
        raise HTTPException(status_code=404, detail="Insight not found")

    return insight


@router.get("/dashboard", response_model=DashboardSummary)
async def get_dashboard(
    days: int = Query(30, ge=1, le=365, description="Number of days to include"),
    model_used: str = Query("grok", description="Model to use for insights"),
    prompt_version: str = Query("zero_shot", description="Prompt version"),
    session: AsyncSession = Depends(get_session),
):
    """Get aggregated dashboard data."""
    cutoff_date = datetime.utcnow() - timedelta(days=days)

    # Total conversations
    total_result = await session.execute(
        select(func.count(Conversation.id)).where(Conversation.inbound == True)
    )
    total_conversations = total_result.scalar() or 0

    # Analyzed conversations
    analyzed_result = await session.execute(
        select(func.count(Insight.id))
        .where(Insight.model_used == model_used)
        .where(Insight.prompt_version == prompt_version)
    )
    analyzed_conversations = analyzed_result.scalar() or 0

    # Get all insights for aggregation
    insights_result = await session.execute(
        select(Insight, Conversation)
        .join(Conversation, Conversation.id == Insight.conversation_id)
        .where(Insight.model_used == model_used)
        .where(Insight.prompt_version == prompt_version)
        .where(Conversation.created_at >= cutoff_date)
    )
    insights_data = insights_result.all()

    # Compute aggregates
    sentiments = []
    cluster_counts = defaultdict(int)
    cluster_sentiments = defaultdict(list)
    cluster_texts = defaultdict(list)
    trend_counts = defaultdict(lambda: {"count": 0, "first_seen": None, "last_seen": None})
    gap_counts = defaultdict(lambda: {"count": 0, "conversations": []})

    for insight, conversation in insights_data:
        if insight.sentiment_score is not None:
            sentiments.append(insight.sentiment_score)

        for cluster in (insight.clusters or []):
            cluster_counts[cluster] += 1
            if insight.sentiment_score is not None:
                cluster_sentiments[cluster].append(insight.sentiment_score)
            if len(cluster_texts[cluster]) < 3:
                cluster_texts[cluster].append(conversation.text[:100])

        for trend in (insight.trends or []):
            trend_counts[trend]["count"] += 1
            if trend_counts[trend]["first_seen"] is None or conversation.created_at < trend_counts[trend]["first_seen"]:
                trend_counts[trend]["first_seen"] = conversation.created_at
            if trend_counts[trend]["last_seen"] is None or conversation.created_at > trend_counts[trend]["last_seen"]:
                trend_counts[trend]["last_seen"] = conversation.created_at

        for gap in (insight.knowledge_gaps or []):
            gap_counts[gap]["count"] += 1
            if len(gap_counts[gap]["conversations"]) < 3:
                gap_counts[gap]["conversations"].append(conversation.id)

    # Calculate averages and distributions
    avg_sentiment = sum(sentiments) / len(sentiments) if sentiments else 0.0

    sentiment_distribution = {
        "negative": len([s for s in sentiments if s < -0.33]),
        "neutral": len([s for s in sentiments if -0.33 <= s <= 0.33]),
        "positive": len([s for s in sentiments if s > 0.33]),
    }

    # Top clusters
    top_clusters = []
    total_cluster_mentions = sum(cluster_counts.values())
    for cluster, count in sorted(cluster_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
        top_clusters.append(ClusterSummary(
            name=cluster,
            count=count,
            percentage=count / total_cluster_mentions * 100 if total_cluster_mentions > 0 else 0,
            sample_texts=cluster_texts[cluster],
            avg_sentiment=sum(cluster_sentiments[cluster]) / len(cluster_sentiments[cluster]) if cluster_sentiments[cluster] else None,
        ))

    # Emerging trends
    emerging_trends = []
    for trend, data in sorted(trend_counts.items(), key=lambda x: x[1]["count"], reverse=True)[:10]:
        emerging_trends.append(TrendSummary(
            name=trend,
            count=data["count"],
            first_seen=data["first_seen"] or datetime.utcnow(),
            last_seen=data["last_seen"] or datetime.utcnow(),
        ))

    # Knowledge gaps
    knowledge_gaps = []
    for gap, data in sorted(gap_counts.items(), key=lambda x: x[1]["count"], reverse=True)[:10]:
        knowledge_gaps.append(KnowledgeGapSummary(
            description=gap,
            count=data["count"],
            sample_conversations=data["conversations"],
        ))

    # Sentiment over time (daily aggregation)
    sentiment_over_time = []
    daily_sentiments = defaultdict(list)
    for insight, conversation in insights_data:
        if insight.sentiment_score is not None:
            day = conversation.created_at.date().isoformat()
            daily_sentiments[day].append(insight.sentiment_score)

    for day in sorted(daily_sentiments.keys()):
        sentiment_over_time.append({
            "date": day,
            "avg_sentiment": sum(daily_sentiments[day]) / len(daily_sentiments[day]),
            "count": len(daily_sentiments[day]),
        })

    return DashboardSummary(
        total_conversations=total_conversations,
        analyzed_conversations=analyzed_conversations,
        avg_sentiment=avg_sentiment,
        sentiment_distribution=sentiment_distribution,
        top_clusters=top_clusters,
        emerging_trends=emerging_trends,
        knowledge_gaps=knowledge_gaps,
        sentiment_over_time=sentiment_over_time,
    )
