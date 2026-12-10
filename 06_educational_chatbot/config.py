"""Configuration loader for Project 6 (AI Educational Chatbot).

Reads the shared global `.env` at the workspace root so all Groq-powered
projects reuse a single `GROQ_API_KEY`.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
GLOBAL_ENV_PATH = ROOT_DIR / ".env"

AVAILABLE_GROQ_MODELS: List[str] = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3-32b",
]

PLACEHOLDER_KEYS = {
    "",
    "your_groq_api_key_here",
    "gsk_your_actual_key_here",
}


@dataclass(frozen=True)
class GroqConfig:
    """Shared Groq API settings loaded from root `.env`."""

    api_key: str
    default_model: str
    timeout: int
    env_path: Path

    @property
    def has_valid_key(self) -> bool:
        return self.api_key not in PLACEHOLDER_KEYS and self.api_key.startswith("gsk_")


def fetch_groq_chat_models(api_key: str) -> List[str]:
    """Query Groq's `/openai/v1/models` endpoint for active text/chat models."""
    cleaned = (api_key or "").strip()
    if cleaned in PLACEHOLDER_KEYS:
        return AVAILABLE_GROQ_MODELS.copy()

    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/models",
        headers={
            "Authorization": f"Bearer {cleaned}",
            "Accept": "application/json",
            "User-Agent": "ai-training-educational-chatbot/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        raw_ids = [
            item["id"]
            for item in payload.get("data", [])
            if isinstance(item, dict)
            and item.get("id")
            and "whisper" not in item["id"].lower()
            and "guard" not in item["id"].lower()
            and "tts" not in item["id"].lower()
        ]
        if not raw_ids:
            return AVAILABLE_GROQ_MODELS.copy()

        live_set = set(raw_ids)
        preferred = [m for m in AVAILABLE_GROQ_MODELS if m in live_set]
        preferred_set = set(preferred)
        others = sorted(m for m in raw_ids if m not in preferred_set)
        return preferred + others
    except Exception:  # noqa: BLE001
        return AVAILABLE_GROQ_MODELS.copy()


def load_global_config() -> GroqConfig:
    """Load Groq settings from the shared root `.env` file."""
    if GLOBAL_ENV_PATH.exists():
        load_dotenv(dotenv_path=GLOBAL_ENV_PATH, override=True)

    raw_key = (os.getenv("GROQ_API_KEY") or "").strip()
    default_model = (os.getenv("GROQ_MODEL") or AVAILABLE_GROQ_MODELS[0]).strip()
    timeout_str = (os.getenv("GROQ_TIMEOUT") or "60").strip()
    try:
        timeout = max(10, int(timeout_str))
    except ValueError:
        timeout = 60

    return GroqConfig(
        api_key=raw_key,
        default_model=default_model,
        timeout=timeout,
        env_path=GLOBAL_ENV_PATH,
    )
