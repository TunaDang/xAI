"""Evaluation framework for measuring model performance."""
import logging
from typing import List, Optional, Dict, Any, Tuple
from collections import defaultdict

import numpy as np
from scipy import stats as scipy_stats
from sklearn.metrics import (
    mean_absolute_error,
    balanced_accuracy_score,
    adjusted_rand_score,
    v_measure_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import (
    Conversation,
    Insight,
    EvaluationLabel,
    EvaluationRun,
    TestSplit,
)
from app.schemas import EvaluationMetrics

logger = logging.getLogger(__name__)


def sentiment_to_class(score: float) -> int:
    """Convert sentiment score to class (0=negative, 1=neutral, 2=positive)."""
    if score < -0.33:
        return 0
    elif score > 0.33:
        return 2
    return 1


def jaccard_similarity(set1: set, set2: set) -> float:
    """Calculate Jaccard similarity between two sets."""
    if not set1 and not set2:
        return 1.0
    if not set1 or not set2:
        return 0.0
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return intersection / union if union > 0 else 0.0


class EvaluationService:
    """Service for evaluating model performance against human labels."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_evaluation_data(
        self,
        model_used: str,
        prompt_version: str,
        test_split: Optional[TestSplit] = None,
    ) -> List[Tuple[EvaluationLabel, Insight]]:
        """
        Get paired evaluation labels and insights for evaluation.

        Returns list of (label, insight) tuples where both exist.
        """
        # Query evaluation labels with matching insights
        query = (
            select(EvaluationLabel, Insight)
            .join(Insight, Insight.conversation_id == EvaluationLabel.conversation_id)
            .where(Insight.model_used == model_used)
            .where(Insight.prompt_version == prompt_version)
        )

        if test_split:
            query = query.where(EvaluationLabel.test_split == test_split)

        # Filter to only labeled examples
        query = query.where(EvaluationLabel.human_sentiment.isnot(None))

        result = await self.session.execute(query)
        return result.all()

    def compute_sentiment_metrics(
        self,
        human_scores: List[float],
        predicted_scores: List[float],
    ) -> Dict[str, float]:
        """Compute sentiment-related metrics."""
        if not human_scores or not predicted_scores:
            return {}

        human_arr = np.array(human_scores)
        pred_arr = np.array(predicted_scores)

        # MAE
        mae = mean_absolute_error(human_arr, pred_arr)

        # Pearson correlation
        if len(human_arr) > 1:
            correlation, _ = scipy_stats.pearsonr(human_arr, pred_arr)
        else:
            correlation = 0.0

        # Balanced accuracy (convert to classes)
        human_classes = [sentiment_to_class(s) for s in human_scores]
        pred_classes = [sentiment_to_class(s) for s in predicted_scores]
        balanced_acc = balanced_accuracy_score(human_classes, pred_classes)

        return {
            "mae": float(mae),
            "correlation": float(correlation),
            "balanced_accuracy": float(balanced_acc),
        }

    def compute_clustering_metrics(
        self,
        human_clusters: List[List[str]],
        predicted_clusters: List[List[str]],
    ) -> Dict[str, float]:
        """
        Compute clustering agreement metrics.

        Uses multi-label encoding to compute ARI and V-measure.
        """
        if not human_clusters or not predicted_clusters:
            return {}

        # Build vocabulary of all cluster labels
        all_labels = set()
        for clusters in human_clusters + predicted_clusters:
            all_labels.update(clusters)

        label_to_idx = {label: idx for idx, label in enumerate(sorted(all_labels))}

        # Compute average Jaccard similarity
        jaccard_scores = []
        for human, pred in zip(human_clusters, predicted_clusters):
            jaccard_scores.append(jaccard_similarity(set(human), set(pred)))

        avg_jaccard = np.mean(jaccard_scores) if jaccard_scores else 0.0

        # For ARI/V-measure, we need single labels - use primary cluster
        human_primary = [clusters[0] if clusters else "none" for clusters in human_clusters]
        pred_primary = [clusters[0] if clusters else "none" for clusters in predicted_clusters]

        # Encode as integers
        combined_labels = set(human_primary + pred_primary)
        label_map = {label: idx for idx, label in enumerate(sorted(combined_labels))}

        human_encoded = [label_map[l] for l in human_primary]
        pred_encoded = [label_map[l] for l in pred_primary]

        ari = adjusted_rand_score(human_encoded, pred_encoded)
        vmeasure = v_measure_score(human_encoded, pred_encoded)

        return {
            "ari": float(ari),
            "vmeasure": float(vmeasure),
            "avg_jaccard": float(avg_jaccard),
        }

    def compute_gaps_metrics(
        self,
        human_gaps: List[List[str]],
        predicted_gaps: List[List[str]],
    ) -> Dict[str, float]:
        """
        Compute knowledge gap detection metrics.

        Uses binary presence/absence for precision/recall.
        """
        if not human_gaps or not predicted_gaps:
            return {}

        # Binary: does the example have any knowledge gaps?
        human_binary = [1 if gaps else 0 for gaps in human_gaps]
        pred_binary = [1 if gaps else 0 for gaps in predicted_gaps]

        # Handle case where all zeros
        if sum(human_binary) == 0 and sum(pred_binary) == 0:
            return {"precision": 1.0, "recall": 1.0, "f1": 1.0}

        precision = precision_score(human_binary, pred_binary, zero_division=0)
        recall = recall_score(human_binary, pred_binary, zero_division=0)
        f1 = f1_score(human_binary, pred_binary, zero_division=0)

        # Also compute set-level Jaccard
        jaccard_scores = []
        for human, pred in zip(human_gaps, predicted_gaps):
            # Normalize strings for comparison
            human_set = {g.lower().strip() for g in human}
            pred_set = {g.lower().strip() for g in pred}
            jaccard_scores.append(jaccard_similarity(human_set, pred_set))

        avg_jaccard = np.mean(jaccard_scores) if jaccard_scores else 0.0

        return {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "avg_jaccard": float(avg_jaccard),
        }

    def compute_trends_metrics(
        self,
        human_trends: List[List[str]],
        predicted_trends: List[List[str]],
        k: int = 5,
    ) -> Dict[str, float]:
        """
        Compute trend detection metrics.

        Precision@k measures what fraction of top-k predicted trends are relevant.
        """
        if not human_trends or not predicted_trends:
            return {}

        # Count trend occurrences across all examples
        human_trend_counts = defaultdict(int)
        pred_trend_counts = defaultdict(int)

        for trends in human_trends:
            for trend in trends:
                human_trend_counts[trend.lower().strip()] += 1

        for trends in predicted_trends:
            for trend in trends:
                pred_trend_counts[trend.lower().strip()] += 1

        # Get top-k predicted trends
        top_predicted = sorted(pred_trend_counts.items(), key=lambda x: x[1], reverse=True)[:k]
        top_predicted_set = {t[0] for t in top_predicted}

        # Get all human trends
        human_trend_set = set(human_trend_counts.keys())

        # Precision@k: how many of top predicted are in human set
        if top_predicted_set:
            precision_at_k = len(top_predicted_set & human_trend_set) / len(top_predicted_set)
        else:
            precision_at_k = 0.0

        # Per-example Jaccard
        jaccard_scores = []
        for human, pred in zip(human_trends, predicted_trends):
            human_set = {t.lower().strip() for t in human}
            pred_set = {t.lower().strip() for t in pred}
            jaccard_scores.append(jaccard_similarity(human_set, pred_set))

        avg_jaccard = np.mean(jaccard_scores) if jaccard_scores else 0.0

        return {
            "precision_at_k": float(precision_at_k),
            "avg_jaccard": float(avg_jaccard),
        }

    async def run_evaluation(
        self,
        name: str,
        model_used: str,
        prompt_version: str,
        test_split: Optional[TestSplit] = None,
        description: Optional[str] = None,
    ) -> EvaluationRun:
        """
        Run full evaluation and save results.

        Args:
            name: Name for this evaluation run
            model_used: Model that was used for predictions
            prompt_version: Prompt version used
            test_split: Optional test split to filter on
            description: Optional description

        Returns:
            EvaluationRun with computed metrics
        """
        # Get evaluation data
        data = await self.get_evaluation_data(model_used, prompt_version, test_split)

        if not data:
            raise ValueError("No evaluation data found for the specified criteria")

        # Extract arrays
        human_sentiments = []
        pred_sentiments = []
        human_clusters = []
        pred_clusters = []
        human_gaps = []
        pred_gaps = []
        human_trends = []
        pred_trends = []

        for label, insight in data:
            if label.human_sentiment is not None and insight.sentiment_score is not None:
                human_sentiments.append(label.human_sentiment)
                pred_sentiments.append(insight.sentiment_score)

            human_clusters.append(label.human_clusters or [])
            pred_clusters.append(insight.clusters or [])

            human_gaps.append(label.human_knowledge_gaps or [])
            pred_gaps.append(insight.knowledge_gaps or [])

            human_trends.append(label.human_trends or [])
            pred_trends.append(insight.trends or [])

        # Compute metrics
        sentiment_metrics = self.compute_sentiment_metrics(human_sentiments, pred_sentiments)
        clustering_metrics = self.compute_clustering_metrics(human_clusters, pred_clusters)
        gaps_metrics = self.compute_gaps_metrics(human_gaps, pred_gaps)
        trends_metrics = self.compute_trends_metrics(human_trends, pred_trends)

        # Create evaluation run record
        eval_run = EvaluationRun(
            name=name,
            description=description,
            model_used=model_used,
            prompt_version=prompt_version,
            test_split=test_split,
            sentiment_mae=sentiment_metrics.get("mae"),
            sentiment_balanced_accuracy=sentiment_metrics.get("balanced_accuracy"),
            sentiment_correlation=sentiment_metrics.get("correlation"),
            clustering_ari=clustering_metrics.get("ari"),
            clustering_vmeasure=clustering_metrics.get("vmeasure"),
            gaps_precision=gaps_metrics.get("precision"),
            gaps_recall=gaps_metrics.get("recall"),
            gaps_f1=gaps_metrics.get("f1"),
            trends_precision_at_k=trends_metrics.get("precision_at_k"),
            num_examples=len(data),
            raw_results={
                "sentiment": sentiment_metrics,
                "clustering": clustering_metrics,
                "gaps": gaps_metrics,
                "trends": trends_metrics,
            },
        )

        self.session.add(eval_run)
        await self.session.flush()

        return eval_run

    async def get_error_breakdown(
        self,
        model_used: str,
        prompt_version: str,
        test_split: Optional[TestSplit] = None,
    ) -> Dict[str, Any]:
        """
        Generate error breakdown by failure type.

        Categories:
        1. Sentiment direction wrong (positive predicted as negative or vice versa)
        2. Neutral misclassification
        3. Cluster mismatch (primary cluster different)
        4. Missing knowledge gaps (human found gap, model didn't)
        5. False positive gaps (model found gap, human didn't)
        6. Trend false positive
        7. Trend false negative
        8. Low confidence on correct predictions
        """
        data = await self.get_evaluation_data(model_used, prompt_version, test_split)

        errors = {
            "sentiment_direction_wrong": [],
            "neutral_misclassification": [],
            "cluster_mismatch": [],
            "missing_knowledge_gaps": [],
            "false_positive_gaps": [],
            "trend_false_positive": [],
            "trend_false_negative": [],
            "low_confidence_correct": [],
        }

        for label, insight in data:
            conv_id = label.conversation_id

            # Sentiment errors
            if label.human_sentiment is not None and insight.sentiment_score is not None:
                human_class = sentiment_to_class(label.human_sentiment)
                pred_class = sentiment_to_class(insight.sentiment_score)

                if (human_class == 0 and pred_class == 2) or (human_class == 2 and pred_class == 0):
                    errors["sentiment_direction_wrong"].append({
                        "conversation_id": conv_id,
                        "human": label.human_sentiment,
                        "predicted": insight.sentiment_score,
                    })
                elif human_class == 1 and pred_class != 1:
                    errors["neutral_misclassification"].append({
                        "conversation_id": conv_id,
                        "human": label.human_sentiment,
                        "predicted": insight.sentiment_score,
                    })

            # Cluster mismatch
            human_primary = (label.human_clusters or ["none"])[0] if label.human_clusters else "none"
            pred_primary = (insight.clusters or ["none"])[0] if insight.clusters else "none"
            if human_primary.lower() != pred_primary.lower():
                errors["cluster_mismatch"].append({
                    "conversation_id": conv_id,
                    "human": human_primary,
                    "predicted": pred_primary,
                })

            # Knowledge gap errors
            human_has_gap = bool(label.human_knowledge_gaps)
            pred_has_gap = bool(insight.knowledge_gaps)

            if human_has_gap and not pred_has_gap:
                errors["missing_knowledge_gaps"].append({
                    "conversation_id": conv_id,
                    "human_gaps": label.human_knowledge_gaps,
                })
            elif not human_has_gap and pred_has_gap:
                errors["false_positive_gaps"].append({
                    "conversation_id": conv_id,
                    "predicted_gaps": insight.knowledge_gaps,
                })

            # Trend errors
            human_trends_set = {t.lower() for t in (label.human_trends or [])}
            pred_trends_set = {t.lower() for t in (insight.trends or [])}

            false_positive_trends = pred_trends_set - human_trends_set
            false_negative_trends = human_trends_set - pred_trends_set

            if false_positive_trends:
                errors["trend_false_positive"].append({
                    "conversation_id": conv_id,
                    "trends": list(false_positive_trends),
                })
            if false_negative_trends:
                errors["trend_false_negative"].append({
                    "conversation_id": conv_id,
                    "trends": list(false_negative_trends),
                })

            # Low confidence on correct predictions
            if insight.confidence and insight.confidence < 0.7:
                # Check if prediction was actually correct
                if label.human_sentiment is not None and insight.sentiment_score is not None:
                    if sentiment_to_class(label.human_sentiment) == sentiment_to_class(insight.sentiment_score):
                        errors["low_confidence_correct"].append({
                            "conversation_id": conv_id,
                            "confidence": insight.confidence,
                        })

        # Compute summary
        summary = {
            category: {
                "count": len(examples),
                "frequency": len(examples) / len(data) if data else 0,
                "examples": examples[:5],  # Top 5 examples
            }
            for category, examples in errors.items()
        }

        return summary
