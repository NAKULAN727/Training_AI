"""Configuration loader for Project 2 (AI Content Creator).

Reads the shared global `.env` at the workspace root so all training projects
reuse a single Hugging Face API key.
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

AVAILABLE_MODELS: List[str] = [
    "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen2.5-72B-Instruct",
    "Qwen/Qwen3-8B",
    "deepseek-ai/DeepSeek-V3",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "HuggingFaceTB/SmolLM3-3B",
]

PLACEHOLDER_KEYS = {
    "",
    "your_huggingface_api_key_here",
    "hf_your_actual_token_here",
}


@dataclass(frozen=True)
class AppConfig:
    """Shared Hugging Face settings loaded from the root `.env`."""

    api_key: str
    default_model: str
    timeout: int
    env_path: Path

    @property
    def has_valid_key(self) -> bool:
        return self.api_key not in PLACEHOLDER_KEYS and self.api_key.startswith("hf_")


def fetch_supported_models(api_key: str) -> List[str]:
    """Query Hugging Face Inference Router for models active on this account."""
    cleaned = (api_key or "").strip()
    if cleaned in PLACEHOLDER_KEYS:
        return AVAILABLE_MODELS.copy()

    req = urllib.request.Request(
        "https://router.huggingface.co/v1/models",
        headers={
            "Authorization": f"Bearer {cleaned}",
            "Accept": "application/json",
            "User-Agent": "ai-training-content-creator/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        live_ids = [
            item["id"]
            for item in payload.get("data", [])
            if isinstance(item, dict) and item.get("id")
        ]
        if not live_ids:
            return AVAILABLE_MODELS.copy()

        live_set = set(live_ids)
        preferred = [m for m in AVAILABLE_MODELS if m in live_set]
        preferred_set = set(preferred)
        others = sorted(m for m in live_ids if m not in preferred_set)
        return preferred + others
    except Exception:  # noqa: BLE001 - fall back smoothly to curated defaults
        return AVAILABLE_MODELS.copy()


def load_global_config() -> AppConfig:
    """Load configuration from the global `.env` file."""
    if GLOBAL_ENV_PATH.exists():
        load_dotenv(dotenv_path=GLOBAL_ENV_PATH, override=True)

    raw_key = (
        os.getenv("HF_API_KEY")
        or os.getenv("HF_TOKEN")
        or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        or ""
    ).strip()

    default_model = (os.getenv("HF_MODEL") or AVAILABLE_MODELS[0]).strip()
    timeout_str = (os.getenv("HF_TIMEOUT") or "60").strip()
    try:
        timeout = max(10, int(timeout_str))
    except ValueError:
        timeout = 60

    return AppConfig(
        api_key=raw_key,
        default_model=default_model,
        timeout=timeout,
        env_path=GLOBAL_ENV_PATH,
    )
