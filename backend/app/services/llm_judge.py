"""LLM-as-judge scoring service."""
import asyncio
import logging
from typing import List, Optional, Dict, Any, Tuple

import numpy as np
from sklearn.metrics import cohen_kappa_score
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import Conversation, Insight, EvaluationLabel, EvaluationRun
from app.services.llm_client import LLMClient
from app.services.grok_client import GrokClient
from app.services.gemini_client import GeminiClient
from app.services.prompts import get_judge_prompt

logger = logging.getLogger(__name__)


class LLMJudgeService:
    """Service for LLM-based evaluation of insight quality."""

    def __init__(
        self,
        judge_client: Optional[LLMClient] = None,
        use_gemini: bool = True,
    ):
        """
        Initialize LLM judge service.

        Args:
            judge_client: LLM client to use for judging
            use_gemini: If True and no client provided, use Gemini as judge
        """
        self.judge_client = judge_client
        self.use_gemini = use_gemini
        self._client_initialized = False

    async def _ensure_client(self):
        """Ensure judge client is initialized."""
        if self.judge_client is None and not self._client_initialized:
            if self.use_gemini:
                self.judge_client = GeminiClient()
            else:
                self.judge_client = GrokClient()
            self._client_initialized = True

    async def score_insight(
        self,
        conversation_text: str,
        insight: Insight,
    ) -> Optional[Dict[str, Any]]:
        """
        Score a single insight using LLM judge.

        Args:
            conversation_text: Original conversation text
            insight: Insight to evaluate

        Returns:
            Dictionary with score (1-5) and explanation
        """
        await self._ensure_client()

        system_prompt, user_prompt = get_judge_prompt(
            text=conversation_text,
            sentiment_score=insight.sentiment_score or 0.0,
            clusters=insight.clusters or [],
            knowledge_gaps=insight.knowledge_gaps or [],
            trends=insight.trends or [],
            confidence=insight.confidence or 0.5,
            reasoning=insight.reasoning or "",
        )

        try:
            response = await self.judge_client.analyze(system_prompt, user_prompt)

            if "score" in response:
                return {
                    "score": int(response["score"]),
                    "explanation": response.get("explanation", ""),
                }
            return None

        except Exception as e:
            logger.error(f"LLM judge error: {e}")
            return None

    async def score_batch(
        self,
        session: AsyncSession,
        model_used: str,
        prompt_version: str,
        limit: int = 100,
        concurrency: int = 5,
    ) -> Dict[str, Any]:
        """
        Score a batch of insights using LLM judge.

        Args:
            session: Database session
            model_used: Model that generated the insights
            prompt_version: Prompt version used
            limit: Maximum number of insights to score
            concurrency: Max concurrent judge calls

        Returns:
            Summary statistics
        """
        # Get insights with their conversations
        query = (
            select(Conversation, Insight)
            .join(Insight, Insight.conversation_id == Conversation.id)
            .where(Insight.model_used == model_used)
            .where(Insight.prompt_version == prompt_version)
            .limit(limit)
        )

        result = await session.execute(query)
        data = result.all()

        if not data:
            return {"error": "No insights found"}

        scores = []
        semaphore = asyncio.Semaphore(concurrency)

        async def score_one(conv: Conversation, insight: Insight) -> Optional[int]:
            async with semaphore:
                result = await self.score_insight(conv.text, insight)
                if result:
                    return result["score"]
                return None

        results = await asyncio.gather(
            *[score_one(conv, insight) for conv, insight in data],
            return_exceptions=True,
        )

        for result in results:
            if isinstance(result, int):
                scores.append(result)

        if not scores:
            return {"error": "No scores collected"}

        return {
            "num_scored": len(scores),
            "avg_score": float(np.mean(scores)),
            "std_score": float(np.std(scores)),
            "min_score": int(min(scores)),
            "max_score": int(max(scores)),
            "score_distribution": {
                str(i): scores.count(i) for i in range(1, 6)
            },
        }

    async def compute_human_agreement(
        self,
        session: AsyncSession,
        model_used: str,
        prompt_version: str,
        limit: int = 100,
    ) -> Dict[str, Any]:
        """
        Compute agreement between LLM judge and human labels.

        Uses Cohen's kappa to measure agreement.
        """
        # Get insights with human labels
        query = (
            select(Conversation, Insight, EvaluationLabel)
            .join(Insight, Insight.conversation_id == Conversation.id)
            .join(EvaluationLabel, EvaluationLabel.conversation_id == Conversation.id)
            .where(Insight.model_used == model_used)
            .where(Insight.prompt_version == prompt_version)
            .where(EvaluationLabel.human_sentiment.isnot(None))
            .limit(limit)
        )

        result = await session.execute(query)
        data = result.all()

        if not data:
            return {"error": "No labeled insights found"}

        llm_scores = []
        human_scores = []

        semaphore = asyncio.Semaphore(5)

        async def get_scores(conv: Conversation, insight: Insight, label: EvaluationLabel):
            async with semaphore:
                judge_result = await self.score_insight(conv.text, insight)
                if judge_result:
                    return judge_result["score"], self._human_to_judge_scale(label)
                return None

        results = await asyncio.gather(
            *[get_scores(conv, insight, label) for conv, insight, label in data],
            return_exceptions=True,
        )

        for result in results:
            if isinstance(result, tuple):
                llm_score, human_score = result
                if llm_score is not None and human_score is not None:
                    llm_scores.append(llm_score)
                    human_scores.append(human_score)

        if len(llm_scores) < 2:
            return {"error": "Not enough data for agreement calculation"}

        # Compute Cohen's kappa
        kappa = cohen_kappa_score(llm_scores, human_scores)

        # Compute correlation
        from scipy import stats
        correlation, p_value = stats.pearsonr(llm_scores, human_scores)

        return {
            "num_examples": len(llm_scores),
            "cohens_kappa": float(kappa),
            "correlation": float(correlation),
            "p_value": float(p_value),
            "interpretation": self._interpret_kappa(kappa),
        }

    def _human_to_judge_scale(self, label: EvaluationLabel) -> int:
        """
        Convert human labels to judge scale (1-5).

        Based on how well the insight would serve its purpose.
        """
        # Heuristic: combine sentiment accuracy and completeness
        score = 3  # Start at average

        # Sentiment labels suggest clear understanding
        if label.human_sentiment is not None:
            if abs(label.human_sentiment) > 0.5:
                score += 1  # Clear sentiment = likely better insight

        # More clusters = more comprehensive
        if label.human_clusters and len(label.human_clusters) >= 2:
            score += 1

        # Has knowledge gaps identified = thorough
        if label.human_knowledge_gaps and len(label.human_knowledge_gaps) > 0:
            score = min(score + 1, 5)

        return max(1, min(5, score))

    def _interpret_kappa(self, kappa: float) -> str:
        """Interpret Cohen's kappa value."""
        if kappa < 0:
            return "Poor (less than chance)"
        elif kappa < 0.20:
            return "Slight agreement"
        elif kappa < 0.40:
            return "Fair agreement"
        elif kappa < 0.60:
            return "Moderate agreement"
        elif kappa < 0.80:
            return "Substantial agreement"
        else:
            return "Almost perfect agreement"

    async def close(self):
        """Close the judge client."""
        if self.judge_client and self._client_initialized:
            await self.judge_client.close()


async def run_llm_judge_evaluation(
    session: AsyncSession,
    eval_run_id: int,
    limit: int = 100,
) -> Dict[str, Any]:
    """
    Run LLM judge evaluation for an existing evaluation run.

    Updates the evaluation run with judge scores.
    """
    # Get evaluation run
    eval_run = await session.get(EvaluationRun, eval_run_id)
    if not eval_run:
        raise ValueError(f"Evaluation run {eval_run_id} not found")

    judge_service = LLMJudgeService(use_gemini=True)

    try:
        # Score insights
        scores = await judge_service.score_batch(
            session,
            eval_run.model_used,
            eval_run.prompt_version,
            limit=limit,
        )

        # Compute human agreement if labels exist
        agreement = await judge_service.compute_human_agreement(
            session,
            eval_run.model_used,
            eval_run.prompt_version,
            limit=limit,
        )

        # Update evaluation run
        if "avg_score" in scores:
            eval_run.llm_judge_avg_score = scores["avg_score"]
        if "cohens_kappa" in agreement:
            eval_run.llm_human_agreement = agreement["cohens_kappa"]

        await session.flush()

        return {
            "judge_scores": scores,
            "human_agreement": agreement,
        }

    finally:
        await judge_service.close()
