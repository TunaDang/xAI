"""Abstract base class for LLM clients."""
from abc import ABC, abstractmethod
from typing import Optional
import json
import re
import logging

from pydantic import ValidationError

from app.schemas import LLMInsightResponse

logger = logging.getLogger(__name__)


class LLMClient(ABC):
    """Abstract base class for LLM API clients."""

    @abstractmethod
    async def analyze(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> dict:
        """
        Send analysis request to LLM.

        Args:
            system_prompt: System prompt for the LLM
            user_prompt: User prompt with the conversation to analyze

        Returns:
            Parsed JSON response from the LLM
        """
        pass

    @abstractmethod
    async def close(self) -> None:
        """Close the client and release resources."""
        pass

    @staticmethod
    def extract_json(text: str) -> Optional[dict]:
        """
        Extract JSON from LLM response text.

        Handles cases where JSON is wrapped in markdown code blocks
        or has extra text before/after.
        """
        if not text:
            return None

        # Try direct JSON parse first
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            pass

        # Try to extract from markdown code block
        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if json_match:
            try:
                return json.loads(json_match.group(1).strip())
            except json.JSONDecodeError:
                pass

        # Try to find JSON object in text
        json_match = re.search(r"\{[\s\S]*\}", text)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass

        # Try to repair common JSON issues
        repaired = LLMClient._repair_json(text)
        if repaired:
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                pass

        logger.warning(f"Failed to extract JSON from response: {text[:200]}...")
        return None

    @staticmethod
    def _repair_json(text: str) -> Optional[str]:
        """Attempt to repair common JSON formatting issues."""
        # Find the JSON-like content
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return None

        json_str = match.group(0)

        # Replace single quotes with double quotes (but not in strings)
        # This is a simplified approach
        json_str = re.sub(r"'([^']*)':", r'"\1":', json_str)

        # Fix trailing commas
        json_str = re.sub(r",\s*}", "}", json_str)
        json_str = re.sub(r",\s*]", "]", json_str)

        # Fix missing quotes around keys
        json_str = re.sub(r"(\{|,)\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:", r'\1"\2":', json_str)

        return json_str

    @staticmethod
    def validate_insight_response(data: dict) -> LLMInsightResponse:
        """
        Validate and normalize LLM response data.

        Args:
            data: Raw parsed JSON from LLM

        Returns:
            Validated LLMInsightResponse

        Raises:
            ValidationError: If data cannot be validated
        """
        # Normalize field names (handle variations)
        normalized = {}

        # Sentiment score
        for key in ["sentiment_score", "sentiment", "score"]:
            if key in data:
                normalized["sentiment_score"] = data[key]
                break

        # Clusters
        for key in ["clusters", "topics", "categories"]:
            if key in data:
                normalized["clusters"] = data[key] if isinstance(data[key], list) else [data[key]]
                break
        if "clusters" not in normalized:
            normalized["clusters"] = []

        # Knowledge gaps
        for key in ["knowledge_gaps", "gaps", "unanswered"]:
            if key in data:
                normalized["knowledge_gaps"] = data[key] if isinstance(data[key], list) else [data[key]]
                break
        if "knowledge_gaps" not in normalized:
            normalized["knowledge_gaps"] = []

        # Trends
        for key in ["trends", "trending", "hashtags"]:
            if key in data:
                normalized["trends"] = data[key] if isinstance(data[key], list) else [data[key]]
                break
        if "trends" not in normalized:
            normalized["trends"] = []

        # Confidence
        for key in ["confidence", "conf"]:
            if key in data:
                normalized["confidence"] = data[key]
                break

        # Reasoning
        for key in ["reasoning", "explanation", "rationale"]:
            if key in data:
                normalized["reasoning"] = data[key]
                break
        if "reasoning" not in normalized:
            normalized["reasoning"] = "No reasoning provided"

        return LLMInsightResponse(**normalized)
