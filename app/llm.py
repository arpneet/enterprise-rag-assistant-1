"""Gemini text generation (JSON mode) with retry."""

import logging
import time

from app.embeddings import NON_RETRYABLE_CODES

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class GeminiGenerator:
    def __init__(
        self,
        api_key: str = "",
        model: str = "gemini-2.5-flash",
        client=None,
        max_retries: int = 3,
        sleep=time.sleep,
    ):
        if client is None:
            if not api_key:
                raise LLMError(
                    "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key."
                )
            from google import genai  # imported here so tests can run without the SDK

            client = genai.Client(api_key=api_key)
        self.client = client
        self.model = model
        self.max_retries = max_retries
        self._sleep = sleep

    def generate_json(self, system_instruction: str, prompt: str) -> str:
        """Return the model's raw text (expected to be JSON). Temperature 0
        keeps answers as repeatable as possible, which matters for evaluation."""
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config={
                        "system_instruction": system_instruction,
                        "response_mime_type": "application/json",
                        "temperature": 0.0,
                    },
                )
                return getattr(response, "text", None) or ""
            except Exception as exc:
                code = getattr(exc, "code", None)
                if code in NON_RETRYABLE_CODES or attempt == self.max_retries:
                    raise LLMError(f"Generation request failed: {exc}") from exc
                delay = 2**attempt
                log.warning("Generation attempt %d failed (%s); retrying in %ss", attempt + 1, exc, delay)
                self._sleep(delay)
        raise LLMError("unreachable")  # pragma: no cover
