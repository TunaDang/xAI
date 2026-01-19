"""Google Gemini API client implementation."""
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


class GeminiAPIError(Exception):
    """Custom exception for Gemini API errors."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


class GeminiClient(LLMClient):
    """Client for Google Gemini API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        timeout: float = 60.0,
    ):
        """
        Initialize Gemini client.

        Args:
            api_key: Gemini API key (defaults to settings)
            model: Model to use (defaults to settings)
            timeout: Request timeout in seconds
        """
        self.api_key = api_key or settings.gemini_api_key
        self.model = model or settings.gemini_model
        self.timeout = timeout

        # Gemini API base URL
        self.api_base = "https://generativelanguage.googleapis.com/v1beta"

        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout),
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.HTTPError, GeminiAPIError)),
        before_sleep=lambda retry_state: logger.warning(
            f"Gemini API retry {retry_state.attempt_number}: {retry_state.outcome.exception()}"
        ),
    )
    async def analyze(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> dict:
        """
        Send analysis request to Gemini API.

        Args:
            system_prompt: System prompt for context
            user_prompt: User prompt with conversation to analyze

        Returns:
            Parsed JSON response

        Raises:
            GeminiAPIError: If API request fails
        """
        # Gemini uses a different API structure
        url = f"{self.api_base}/models/{self.model}:generateContent"

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": f"{system_prompt}\n\n{user_prompt}"}
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.3,
                "maxOutputTokens": 1000,
            },
        }

        try:
            response = await self.client.post(
                url,
                json=payload,
                params={"key": self.api_key},
            )

            if response.status_code == 429:
                raise GeminiAPIError("Rate limit exceeded", status_code=429)

            if response.status_code != 200:
                error_detail = response.text
                raise GeminiAPIError(
                    f"Gemini API error: {response.status_code} - {error_detail}",
                    status_code=response.status_code,
                )

            data = response.json()

            # Extract content from Gemini response format
            candidates = data.get("candidates", [])
            if not candidates:
                raise GeminiAPIError("No candidates in Gemini response")

            content = candidates[0].get("content", {}).get("parts", [{}])[0].get("text", "")

            if not content:
                raise GeminiAPIError("Empty response from Gemini API")

            # Parse JSON from response
            parsed = self.extract_json(content)

            if parsed is None:
                raise GeminiAPIError(f"Failed to parse JSON from response: {content[:200]}")

            return parsed

        except httpx.HTTPError as e:
            logger.error(f"HTTP error calling Gemini API: {e}")
            raise

    async def close(self) -> None:
        """Close the HTTP client."""
        await self.client.aclose()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()


async def get_gemini_client() -> GeminiClient:
    """Get a Gemini client instance."""
    return GeminiClient()
