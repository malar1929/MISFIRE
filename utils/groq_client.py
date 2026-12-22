from __future__ import annotations

from groq import Groq

from config import GROQ_API_KEY, GROQ_TIMEOUT_SECONDS


class GroqConfigurationError(RuntimeError):
    """Groq is not configured for live analysis."""


def create_groq_client() -> Groq:
    api_key = GROQ_API_KEY
    if not api_key or api_key.strip().lower() in {
        "your_api_key_here",
        "your_groq_api_key",
        "replace_me",
        "changeme",
    }:
        raise GroqConfigurationError(
            "Groq is not configured. Add a valid GROQ_API_KEY to the project .env file, then restart MISFIRE."
        )
    return Groq(api_key=api_key, timeout=GROQ_TIMEOUT_SECONDS, max_retries=0)


__all__ = ["GroqConfigurationError", "create_groq_client"]
