"""Pydantic schemas for request/response validation."""
from datetime import datetime
from typing import Optional, List
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class TestSplitEnum(str, Enum):
    """Test split categories."""
    NORMAL = "normal"
    AMBIGUOUS = "ambiguous"
    TIME_SPIKE = "time_spike"
    HARD_CASES = "hard_cases"


# ============== Conversation Schemas ==============

class ConversationBase(BaseModel):
    """Base conversation schema."""
    tweet_id: str
    author_id: str
    inbound: bool
    created_at: datetime
    text: str
    response_tweet_id: Optional[str] = None
    in_response_to_tweet_id: Optional[str] = None
    thread_id: Optional[str] = None


class ConversationCreate(ConversationBase):
    """Schema for creating a conversation."""
    pass


class ConversationResponse(ConversationBase):
    """Schema for conversation response."""
    id: int

    class Config:
        from_attributes = True


class ConversationWithInsights(ConversationResponse):
    """Conversation with its insights."""
    insights: List["InsightResponse"] = []

    class Config:
        from_attributes = True


# ============== Insight Schemas ==============

class InsightBase(BaseModel):
    """Base insight schema matching Grok response format."""
    sentiment_score: Optional[float] = Field(None, ge=-1.0, le=1.0)
    clusters: Optional[List[str]] = None
    knowledge_gaps: Optional[List[str]] = None
    trends: Optional[List[str]] = None
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    reasoning: Optional[str] = None


class InsightCreate(InsightBase):
    """Schema for creating an insight."""
    conversation_id: int
    model_used: str
    prompt_version: str
    raw_response: Optional[str] = None


class InsightResponse(InsightBase):
    """Schema for insight response."""
    id: int
    conversation_id: int
    model_used: str
    prompt_version: str
    created_at: datetime

    class Config:
        from_attributes = True


class LLMInsightResponse(BaseModel):
    """Schema for validating raw LLM insight response."""
    sentiment_score: float = Field(..., ge=-1.0, le=1.0)
    clusters: List[str] = Field(default_factory=list)
    knowledge_gaps: List[str] = Field(default_factory=list)
    trends: List[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: str

    @field_validator('sentiment_score', mode='before')
    @classmethod
    def clamp_sentiment(cls, v):
        """Clamp sentiment score to valid range."""
        if v is None:
            return 0.0
        return max(-1.0, min(1.0, float(v)))

    @field_validator('confidence', mode='before')
    @classmethod
    def clamp_confidence(cls, v):
        """Clamp confidence to valid range."""
        if v is None:
            return 0.5
        return max(0.0, min(1.0, float(v)))


# ============== Evaluation Schemas ==============

class EvaluationLabelBase(BaseModel):
    """Base evaluation label schema."""
    human_sentiment: Optional[float] = Field(None, ge=-1.0, le=1.0)
    human_clusters: Optional[List[str]] = None
    human_knowledge_gaps: Optional[List[str]] = None
    human_trends: Optional[List[str]] = None
    test_split: TestSplitEnum
    labeled_by: Optional[str] = None
    notes: Optional[str] = None


class EvaluationLabelCreate(EvaluationLabelBase):
    """Schema for creating an evaluation label."""
    conversation_id: int


class EvaluationLabelUpdate(BaseModel):
    """Schema for updating an evaluation label."""
    human_sentiment: Optional[float] = Field(None, ge=-1.0, le=1.0)
    human_clusters: Optional[List[str]] = None
    human_knowledge_gaps: Optional[List[str]] = None
    human_trends: Optional[List[str]] = None
    labeled_by: Optional[str] = None
    notes: Optional[str] = None


class EvaluationLabelResponse(EvaluationLabelBase):
    """Schema for evaluation label response."""
    id: int
    conversation_id: int
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class ConversationForLabeling(BaseModel):
    """Conversation with existing label for labeling UI."""
    conversation: ConversationResponse
    existing_label: Optional[EvaluationLabelResponse] = None
    latest_insight: Optional[InsightResponse] = None


# ============== Analysis Job Schemas ==============

class AnalysisJobCreate(BaseModel):
    """Schema for creating an analysis job."""
    model_used: str = "grok"
    prompt_version: str = "zero_shot"
    conversation_ids: Optional[List[int]] = None  # If None, analyze all


class AnalysisJobResponse(BaseModel):
    """Schema for analysis job response."""
    id: int
    status: str
    total_conversations: int
    processed_conversations: int
    failed_conversations: int
    model_used: str
    prompt_version: str
    error_message: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    created_at: datetime

    class Config:
        from_attributes = True


# ============== Evaluation Run Schemas ==============

class EvaluationRunCreate(BaseModel):
    """Schema for creating an evaluation run."""
    name: str
    description: Optional[str] = None
    model_used: str
    prompt_version: str
    test_split: Optional[TestSplitEnum] = None


class EvaluationMetrics(BaseModel):
    """Schema for evaluation metrics."""
    sentiment_mae: Optional[float] = None
    sentiment_balanced_accuracy: Optional[float] = None
    sentiment_correlation: Optional[float] = None
    clustering_ari: Optional[float] = None
    clustering_vmeasure: Optional[float] = None
    gaps_precision: Optional[float] = None
    gaps_recall: Optional[float] = None
    gaps_f1: Optional[float] = None
    trends_precision_at_k: Optional[float] = None
    llm_judge_avg_score: Optional[float] = None
    llm_human_agreement: Optional[float] = None


class EvaluationRunResponse(BaseModel):
    """Schema for evaluation run response."""
    id: int
    name: str
    description: Optional[str] = None
    model_used: str
    prompt_version: str
    test_split: Optional[TestSplitEnum] = None
    metrics: EvaluationMetrics
    num_examples: Optional[int] = None
    created_at: datetime

    class Config:
        from_attributes = True


# ============== Aggregated Insights Schemas ==============

class ClusterSummary(BaseModel):
    """Summary of a topic cluster."""
    name: str
    count: int
    percentage: float
    sample_texts: List[str] = []
    avg_sentiment: Optional[float] = None


class TrendSummary(BaseModel):
    """Summary of a detected trend."""
    name: str
    count: int
    first_seen: datetime
    last_seen: datetime
    growth_rate: Optional[float] = None


class KnowledgeGapSummary(BaseModel):
    """Summary of a knowledge gap."""
    description: str
    count: int
    sample_conversations: List[int] = []


class DashboardSummary(BaseModel):
    """Aggregated dashboard data."""
    total_conversations: int
    analyzed_conversations: int
    avg_sentiment: float
    sentiment_distribution: dict  # negative, neutral, positive counts
    top_clusters: List[ClusterSummary]
    emerging_trends: List[TrendSummary]
    knowledge_gaps: List[KnowledgeGapSummary]
    sentiment_over_time: List[dict]  # [{date, avg_sentiment, count}]


# Update forward references
ConversationWithInsights.model_rebuild()
