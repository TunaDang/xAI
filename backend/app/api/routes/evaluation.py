"""API routes for evaluation and labeling."""
from typing import Optional, List

from fastapi import APIRouter, Depends, HTTPException, Query, BackgroundTasks
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.database import get_session
from app.models import Conversation, Insight, EvaluationLabel, EvaluationRun, TestSplit
from app.schemas import (
    EvaluationLabelCreate,
    EvaluationLabelUpdate,
    EvaluationLabelResponse,
    EvaluationRunCreate,
    EvaluationRunResponse,
    EvaluationMetrics,
    ConversationForLabeling,
    ConversationResponse,
    InsightResponse,
    TestSplitEnum,
)
from app.services.evaluation import EvaluationService
from app.services.llm_judge import run_llm_judge_evaluation

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


# ============== Labeling Endpoints ==============

@router.get("/labeling/next", response_model=ConversationForLabeling)
async def get_next_for_labeling(
    test_split: TestSplitEnum = Query(..., description="Test split to label"),
    session: AsyncSession = Depends(get_session),
):
    """
    Get the next conversation to label for a given test split.

    Only returns conversations that have already been analyzed (have insights).
    """
    # Find conversations that need labeling
    # First, get IDs of fully labeled conversations
    labeled_subquery = (
        select(EvaluationLabel.conversation_id)
        .where(EvaluationLabel.test_split == TestSplit(test_split.value))
        .where(EvaluationLabel.human_sentiment.isnot(None))
    )

    # Get IDs of conversations that have been analyzed (have insights)
    analyzed_subquery = (
        select(Insight.conversation_id)
        .distinct()
    )

    # Get a conversation that:
    # 1. Is inbound (customer message)
    # 2. Has been analyzed (has insights)
    # 3. Has not been labeled for this split yet
    query = (
        select(Conversation)
        .where(Conversation.inbound == True)
        .where(Conversation.id.in_(analyzed_subquery))
        .where(Conversation.id.notin_(labeled_subquery))
        .order_by(func.random())
        .limit(1)
    )

    result = await session.execute(query)
    conversation = result.scalar_one_or_none()

    if not conversation:
        raise HTTPException(
            status_code=404,
            detail=f"No more analyzed conversations to label for split: {test_split.value}. Run analysis first."
        )

    # Check for existing partial label
    label_result = await session.execute(
        select(EvaluationLabel)
        .where(EvaluationLabel.conversation_id == conversation.id)
        .where(EvaluationLabel.test_split == TestSplit(test_split.value))
    )
    existing_label = label_result.scalar_one_or_none()

    # Get latest insight if available
    insight_result = await session.execute(
        select(Insight)
        .where(Insight.conversation_id == conversation.id)
        .order_by(Insight.created_at.desc())
        .limit(1)
    )
    latest_insight = insight_result.scalar_one_or_none()

    return ConversationForLabeling(
        conversation=ConversationResponse.model_validate(conversation),
        existing_label=EvaluationLabelResponse.model_validate(existing_label) if existing_label else None,
        latest_insight=InsightResponse.model_validate(latest_insight) if latest_insight else None,
    )


@router.post("/labels", response_model=EvaluationLabelResponse)
async def create_label(
    label: EvaluationLabelCreate,
    session: AsyncSession = Depends(get_session),
):
    """Create or update an evaluation label."""
    # Check if conversation exists
    conv_result = await session.execute(
        select(Conversation).where(Conversation.id == label.conversation_id)
    )
    if not conv_result.scalar_one_or_none():
        raise HTTPException(status_code=404, detail="Conversation not found")

    # Check for existing label
    existing_result = await session.execute(
        select(EvaluationLabel)
        .where(EvaluationLabel.conversation_id == label.conversation_id)
        .where(EvaluationLabel.test_split == TestSplit(label.test_split.value))
    )
    existing = existing_result.scalar_one_or_none()

    if existing:
        # Update existing
        for key, value in label.model_dump(exclude_unset=True).items():
            if key != "conversation_id":
                setattr(existing, key, value)
        await session.flush()
        return existing

    # Create new
    db_label = EvaluationLabel(
        conversation_id=label.conversation_id,
        human_sentiment=label.human_sentiment,
        human_clusters=label.human_clusters,
        human_knowledge_gaps=label.human_knowledge_gaps,
        human_trends=label.human_trends,
        test_split=TestSplit(label.test_split.value),
        labeled_by=label.labeled_by,
        notes=label.notes,
    )
    session.add(db_label)
    await session.flush()

    return db_label


@router.get("/labels", response_model=List[EvaluationLabelResponse])
async def list_labels(
    test_split: Optional[TestSplitEnum] = Query(None),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    session: AsyncSession = Depends(get_session),
):
    """List evaluation labels."""
    query = select(EvaluationLabel)

    if test_split:
        query = query.where(EvaluationLabel.test_split == TestSplit(test_split.value))

    query = query.order_by(EvaluationLabel.created_at.desc()).offset(skip).limit(limit)

    result = await session.execute(query)
    return result.scalars().all()


@router.get("/labels/stats")
async def get_labeling_stats(
    session: AsyncSession = Depends(get_session),
):
    """Get labeling progress statistics."""
    stats = {}

    for split in TestSplit:
        # Total labeled
        labeled_result = await session.execute(
            select(func.count(EvaluationLabel.id))
            .where(EvaluationLabel.test_split == split)
            .where(EvaluationLabel.human_sentiment.isnot(None))
        )
        labeled = labeled_result.scalar() or 0

        # Partial (started but not complete)
        partial_result = await session.execute(
            select(func.count(EvaluationLabel.id))
            .where(EvaluationLabel.test_split == split)
            .where(EvaluationLabel.human_sentiment.is_(None))
        )
        partial = partial_result.scalar() or 0

        stats[split.value] = {
            "labeled": labeled,
            "partial": partial,
            "target": 50 if split == TestSplit.NORMAL else 25,
        }

    return stats


# ============== Evaluation Run Endpoints ==============

@router.post("/runs", response_model=EvaluationRunResponse)
async def create_evaluation_run(
    run_request: EvaluationRunCreate,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_session),
):
    """
    Create and run a new evaluation.

    Computes metrics comparing model predictions to human labels.
    """
    eval_service = EvaluationService(session)

    try:
        eval_run = await eval_service.run_evaluation(
            name=run_request.name,
            model_used=run_request.model_used,
            prompt_version=run_request.prompt_version,
            test_split=TestSplit(run_request.test_split.value) if run_request.test_split else None,
            description=run_request.description,
        )

        await session.commit()

        # Run LLM judge in background
        background_tasks.add_task(
            run_judge_background,
            eval_run.id,
        )

        # Build response with metrics
        return EvaluationRunResponse(
            id=eval_run.id,
            name=eval_run.name,
            description=eval_run.description,
            model_used=eval_run.model_used,
            prompt_version=eval_run.prompt_version,
            test_split=TestSplitEnum(eval_run.test_split.value) if eval_run.test_split else None,
            metrics=EvaluationMetrics(
                sentiment_mae=eval_run.sentiment_mae,
                sentiment_balanced_accuracy=eval_run.sentiment_balanced_accuracy,
                sentiment_correlation=eval_run.sentiment_correlation,
                clustering_ari=eval_run.clustering_ari,
                clustering_vmeasure=eval_run.clustering_vmeasure,
                gaps_precision=eval_run.gaps_precision,
                gaps_recall=eval_run.gaps_recall,
                gaps_f1=eval_run.gaps_f1,
                trends_precision_at_k=eval_run.trends_precision_at_k,
                llm_judge_avg_score=eval_run.llm_judge_avg_score,
                llm_human_agreement=eval_run.llm_human_agreement,
            ),
            num_examples=eval_run.num_examples,
            created_at=eval_run.created_at,
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


async def run_judge_background(eval_run_id: int):
    """Background task to run LLM judge evaluation."""
    from app.database import get_session_context

    try:
        async with get_session_context() as session:
            await run_llm_judge_evaluation(session, eval_run_id)
            await session.commit()
    except Exception as e:
        print(f"LLM judge evaluation failed for run {eval_run_id}: {e}")


@router.get("/runs", response_model=List[EvaluationRunResponse])
async def list_evaluation_runs(
    skip: int = Query(0, ge=0),
    limit: int = Query(10, ge=1, le=100),
    model_used: Optional[str] = Query(None),
    session: AsyncSession = Depends(get_session),
):
    """List evaluation runs."""
    query = select(EvaluationRun)

    if model_used:
        query = query.where(EvaluationRun.model_used == model_used)

    query = query.order_by(EvaluationRun.created_at.desc()).offset(skip).limit(limit)

    result = await session.execute(query)
    runs = result.scalars().all()

    return [
        EvaluationRunResponse(
            id=run.id,
            name=run.name,
            description=run.description,
            model_used=run.model_used,
            prompt_version=run.prompt_version,
            test_split=TestSplitEnum(run.test_split.value) if run.test_split else None,
            metrics=EvaluationMetrics(
                sentiment_mae=run.sentiment_mae,
                sentiment_balanced_accuracy=run.sentiment_balanced_accuracy,
                sentiment_correlation=run.sentiment_correlation,
                clustering_ari=run.clustering_ari,
                clustering_vmeasure=run.clustering_vmeasure,
                gaps_precision=run.gaps_precision,
                gaps_recall=run.gaps_recall,
                gaps_f1=run.gaps_f1,
                trends_precision_at_k=run.trends_precision_at_k,
                llm_judge_avg_score=run.llm_judge_avg_score,
                llm_human_agreement=run.llm_human_agreement,
            ),
            num_examples=run.num_examples,
            created_at=run.created_at,
        )
        for run in runs
    ]


@router.get("/runs/{run_id}", response_model=EvaluationRunResponse)
async def get_evaluation_run(
    run_id: int,
    session: AsyncSession = Depends(get_session),
):
    """Get a single evaluation run."""
    result = await session.execute(
        select(EvaluationRun).where(EvaluationRun.id == run_id)
    )
    run = result.scalar_one_or_none()

    if not run:
        raise HTTPException(status_code=404, detail="Evaluation run not found")

    return EvaluationRunResponse(
        id=run.id,
        name=run.name,
        description=run.description,
        model_used=run.model_used,
        prompt_version=run.prompt_version,
        test_split=TestSplitEnum(run.test_split.value) if run.test_split else None,
        metrics=EvaluationMetrics(
            sentiment_mae=run.sentiment_mae,
            sentiment_balanced_accuracy=run.sentiment_balanced_accuracy,
            sentiment_correlation=run.sentiment_correlation,
            clustering_ari=run.clustering_ari,
            clustering_vmeasure=run.clustering_vmeasure,
            gaps_precision=run.gaps_precision,
            gaps_recall=run.gaps_recall,
            gaps_f1=run.gaps_f1,
            trends_precision_at_k=run.trends_precision_at_k,
            llm_judge_avg_score=run.llm_judge_avg_score,
            llm_human_agreement=run.llm_human_agreement,
        ),
        num_examples=run.num_examples,
        created_at=run.created_at,
    )


@router.get("/runs/{run_id}/errors")
async def get_error_breakdown(
    run_id: int,
    session: AsyncSession = Depends(get_session),
):
    """Get error breakdown for an evaluation run."""
    # Get the run
    result = await session.execute(
        select(EvaluationRun).where(EvaluationRun.id == run_id)
    )
    run = result.scalar_one_or_none()

    if not run:
        raise HTTPException(status_code=404, detail="Evaluation run not found")

    eval_service = EvaluationService(session)
    errors = await eval_service.get_error_breakdown(
        run.model_used,
        run.prompt_version,
        run.test_split,
    )

    return errors


@router.get("/compare")
async def compare_runs(
    run_ids: List[int] = Query(..., description="List of run IDs to compare"),
    session: AsyncSession = Depends(get_session),
):
    """Compare multiple evaluation runs."""
    result = await session.execute(
        select(EvaluationRun).where(EvaluationRun.id.in_(run_ids))
    )
    runs = result.scalars().all()

    if len(runs) != len(run_ids):
        raise HTTPException(status_code=404, detail="One or more runs not found")

    comparison = []
    for run in runs:
        comparison.append({
            "id": run.id,
            "name": run.name,
            "model_used": run.model_used,
            "prompt_version": run.prompt_version,
            "test_split": run.test_split.value if run.test_split else None,
            "metrics": {
                "sentiment_mae": run.sentiment_mae,
                "sentiment_balanced_accuracy": run.sentiment_balanced_accuracy,
                "clustering_ari": run.clustering_ari,
                "gaps_f1": run.gaps_f1,
                "llm_judge_avg_score": run.llm_judge_avg_score,
            },
            "num_examples": run.num_examples,
        })

    return comparison
