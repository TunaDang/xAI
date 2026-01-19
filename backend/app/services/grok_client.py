"""Grok API client implementation."""
import logging
from typing import Optional

import httpx
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from app.config import get_settings
from app.services.llm_client import LLMClient

logger = logging.getLogger(__name__)
settings = get_settings()


class GrokAPIError(Exception):
    """Custom exception for Grok API errors."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


class GrokClient(LLMClient):
    """Client for xAI Grok API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 60.0,
    ):
        """
        Initialize Grok client.

        Args:
            api_key: Grok API key (defaults to settings)
            api_base: Grok API base URL (defaults to settings)
            model: Model to use (defaults to settings)
            timeout: Request timeout in seconds
        """
        self.api_key = api_key or settings.grok_api_key
        self.api_base = api_base or settings.grok_api_base
        self.model = model or settings.grok_model
        self.timeout = timeout

        self.client = httpx.AsyncClient(
            base_url=self.api_base,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            timeout=httpx.Timeout(timeout),
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.HTTPError, GrokAPIError)),
        before_sleep=lambda retry_state: logger.warning(
            f"Grok API retry {retry_state.attempt_number}: {retry_state.outcome.exception()}"
        ),
    )
    async def analyze(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> dict:
        """
        Send analysis request to Grok API.

        Args:
            system_prompt: System prompt for context
            user_prompt: User prompt with conversation to analyze

        Returns:
            Parsed JSON response

        Raises:
            GrokAPIError: If API request fails
        """
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.3,  # Lower temperature for more consistent analysis
            "max_tokens": 1000,
        }

        try:
            response = await self.client.post("/chat/completions", json=payload)

            if response.status_code == 429:
                raise GrokAPIError("Rate limit exceeded", status_code=429)

            if response.status_code != 200:
                error_detail = response.text
                raise GrokAPIError(
                    f"Grok API error: {response.status_code} - {error_detail}",
                    status_code=response.status_code,
                )

            data = response.json()

            # Extract content from response
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")

            if not content:
                raise GrokAPIError("Empty response from Grok API")

            # Parse JSON from response
            parsed = self.extract_json(content)

            if parsed is None:
                raise GrokAPIError(f"Failed to parse JSON from response: {content[:200]}")

            return parsed

        except httpx.HTTPError as e:
            logger.error(f"HTTP error calling Grok API: {e}")
            raise

    async def close(self) -> None:
        """Close the HTTP client."""
        await self.client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()


async def get_grok_client() -> GrokClient:
    """Get a Grok client instance."""
    return GrokClient()
