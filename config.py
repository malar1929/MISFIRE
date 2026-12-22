from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

GROQ_API_KEY = (
    os.getenv("GROQ_API_KEY") or os.getenv("GROK_API_KEY", "")
).strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b"
GROQ_TIMEOUT_SECONDS = 60
MAX_INSTRUCTION_CHARACTERS = 12_000
MAX_INSTRUCTION_SENTENCES = 50
