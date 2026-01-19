"""SQLAlchemy database models."""
from datetime import datetime
from typing import Optional
import enum

from sqlalchemy import (
    Column, Integer, String, Float, Boolean, DateTime,
    Text, ForeignKey, Enum, JSON, Index
)
from sqlalchemy.orm import relationship, DeclarativeBase


class Base(DeclarativeBase):
    """Base class for all models."""
    pass


class TestSplit(str, enum.Enum):
    """Test split categories for evaluation."""
    NORMAL = "normal"
    AMBIGUOUS = "ambiguous"
    TIME_SPIKE = "time_spike"
    HARD_CASES = "hard_cases"


class Conversation(Base):
    """Model for storing Twitter conversations."""
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    tweet_id = Column(String(50), unique=True, nullable=False, index=True)
    author_id = Column(String(50), nullable=False, index=True)
    inbound = Column(Boolean, nullable=False)
    created_at = Column(DateTime, nullable=False, index=True)
    text = Column(Text, nullable=False)
    response_tweet_id = Column(String(255), nullable=True)
    in_response_to_tweet_id = Column(String(50), nullable=True, index=True)
    thread_id = Column(String(50), nullable=True, index=True)

    # Relationships
    insights = relationship("Insight", back_populates="conversation", cascade="all, delete-orphan")
    evaluation_labels = relationship("EvaluationLabel", back_populates="conversation", cascade="all, delete-orphan")

    __table_args__ = (
        Index('idx_author_created', 'author_id', 'created_at'),
    )


class Insight(Base):
    """Model for storing AI-generated insights."""
    __tablename__ = "insights"

    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(Integer, ForeignKey("conversations.id"), nullable=False, index=True)
    sentiment_score = Column(Float, nullable=True)  # -1.0 to 1.0
    clusters = Column(JSON, nullable=True)  # List of cluster labels
    knowledge_gaps = Column(JSON, nullable=True)  # List of identified gaps
    trends = Column(JSON, nullable=True)  # List of trend indicators
    confidence = Column(Float, nullable=True)  # 0.0 to 1.0
    reasoning = Column(Text, nullable=True)
    model_used = Column(String(50), nullable=False)
    prompt_version = Column(String(50), nullable=False)
    raw_response = Column(Text, nullable=True)  # Store raw LLM response for debugging
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Relationships
    conversation = relationship("Conversation", back_populates="insights")

    __table_args__ = (
        Index('idx_model_prompt', 'model_used', 'prompt_version'),
    )


class EvaluationLabel(Base):
    """Model for storing human-labeled evaluation data."""
    __tablename__ = "evaluation_labels"

    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(Integer, ForeignKey("conversations.id"), nullable=False, index=True)
    human_sentiment = Column(Float, nullable=True)  # -1.0 to 1.0
    human_clusters = Column(JSON, nullable=True)  # List of human-assigned clusters
    human_knowledge_gaps = Column(JSON, nullable=True)  # Human-identified gaps
    human_trends = Column(JSON, nullable=True)  # Human-identified trends
    test_split = Column(Enum(TestSplit), nullable=False, index=True)
    labeled_by = Column(String(100), nullable=True)
    notes = Column(Text, nullable=True)  # Additional labeler notes
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    # Relationships
    conversation = relationship("Conversation", back_populates="evaluation_labels")


class EvaluationRun(Base):
    """Model for storing evaluation run results."""
    __tablename__ = "evaluation_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(100), nullable=False)
    description = Column(Text, nullable=True)
    model_used = Column(String(50), nullable=False)
    prompt_version = Column(String(50), nullable=False)
    test_split = Column(Enum(TestSplit), nullable=True)  # None means all splits

    # Metrics
    sentiment_mae = Column(Float, nullable=True)
    sentiment_balanced_accuracy = Column(Float, nullable=True)
    sentiment_correlation = Column(Float, nullable=True)
    clustering_ari = Column(Float, nullable=True)  # Adjusted Rand Index
    clustering_vmeasure = Column(Float, nullable=True)
    gaps_precision = Column(Float, nullable=True)
    gaps_recall = Column(Float, nullable=True)
    gaps_f1 = Column(Float, nullable=True)
    trends_precision_at_k = Column(Float, nullable=True)

    # LLM Judge metrics
    llm_judge_avg_score = Column(Float, nullable=True)
    llm_human_agreement = Column(Float, nullable=True)  # Cohen's kappa

    # Metadata
    num_examples = Column(Integer, nullable=True)
    raw_results = Column(JSON, nullable=True)  # Detailed per-example results
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class AnalysisJob(Base):
    """Model for tracking analysis batch jobs."""
    __tablename__ = "analysis_jobs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    status = Column(String(20), nullable=False, default="pending")  # pending, running, completed, failed
    total_conversations = Column(Integer, nullable=False)
    processed_conversations = Column(Integer, nullable=False, default=0)
    failed_conversations = Column(Integer, nullable=False, default=0)
    model_used = Column(String(50), nullable=False)
    prompt_version = Column(String(50), nullable=False)
    error_message = Column(Text, nullable=True)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
