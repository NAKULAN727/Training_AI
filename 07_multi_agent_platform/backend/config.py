"""Centralized configuration for the Multi-Agent AI Intelligence Platform.

Loads environment variables from the workspace root `.env` (shared across all
projects) and an optional project-local `.env` without ever exposing secrets
to the frontend.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

PLATFORM_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = PLATFORM_DIR.parent
ROOT_ENV_PATH = WORKSPACE_ROOT / ".env"
LOCAL_ENV_PATH = PLATFORM_DIR / ".env"

DATA_DIR = PLATFORM_DIR / "data"
UPLOADS_DIR = PLATFORM_DIR / "uploads"
FRONTEND_DIR = PLATFORM_DIR / "frontend"
DB_PATH = DATA_DIR / "platform.db"
LOG_PATH = DATA_DIR / "platform.log"

GROQ_PLACEHOLDERS = {"", "your_groq_api_key_here", "gsk_your_actual_key_here", "gsk_your_groq_api_key_here"}
HF_PLACEHOLDERS = {"", "your_huggingface_api_key_here", "hf_your_actual_token_here", "hf_your_huggingface_token_here"}

DEFAULT_TEXT_MODELS = {
    "groq": [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "openai/gpt-oss-120b",
        "qwen/qwen3-32b",
    ],
    "huggingface": [
        "meta-llama/Llama-3.1-8B-Instruct",
        "Qwen/Qwen2.5-72B-Instruct",
        "Qwen/Qwen3-8B",
        "deepseek-ai/DeepSeek-V3",
    ],
}

DEFAULT_VISION_MODELS = {
    "groq": [
        "qwen/qwen3.8-27b",
    ],
    "huggingface": [
        "Qwen/Qwen2.5-VL-7B-Instruct",
        "Qwen/Qwen3-VL-8B-Instruct",
        "Qwen/Qwen2.5-VL-72B-Instruct",
        "meta-llama/Llama-3.2-11B-Vision-Instruct",
    ],
}

RETIRED_GROQ_MODELS = {
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
}

DEFAULT_STT_MODELS = ["whisper-large-v3-turbo", "whisper-large-v3"]
DEFAULT_TTS_MODELS = ["canopylabs/orpheus-v1-english"]
DEFAULT_TTS_VOICES = ["troy", "autumn", "diana", "hannah", "austin", "daniel"]


@dataclass(frozen=True)
class PlatformSettings:
    """Immutable environment configuration snapshot."""

    groq_api_key: str
    hf_api_key: str
    default_provider: str
    text_model: str
    hf_text_model: str
    vision_model: str
    stt_model: str
    tts_model: str
    tts_voice: str
    timeout: int
    rate_limit_per_min: int
    max_upload_mb: int
    log_level: str

    @property
    def groq_configured(self) -> bool:
        return self.groq_api_key not in GROQ_PLACEHOLDERS and self.groq_api_key.startswith("gsk_")

    @property
    def hf_configured(self) -> bool:
        return self.hf_api_key not in HF_PLACEHOLDERS and self.hf_api_key.startswith("hf_")


def load_settings() -> PlatformSettings:
    """Load environment configuration from root and project `.env` files."""
    if ROOT_ENV_PATH.exists():
        load_dotenv(dotenv_path=ROOT_ENV_PATH, override=True)
    if LOCAL_ENV_PATH.exists():
        load_dotenv(dotenv_path=LOCAL_ENV_PATH, override=True)

    groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
    hf_key = (
        os.getenv("HF_API_KEY")
        or os.getenv("HF_TOKEN")
        or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        or ""
    ).strip()

    default_provider = (os.getenv("DEFAULT_AI_PROVIDER") or ("groq" if groq_key else "huggingface")).strip().lower()
    if default_provider not in ("groq", "huggingface"):
        default_provider = "groq"

    def _int_env(name: str, default: int, minimum: int = 1) -> int:
        try:
            return max(minimum, int((os.getenv(name) or str(default)).strip()))
        except ValueError:
            return default

    return PlatformSettings(
        groq_api_key=groq_key,
        hf_api_key=hf_key,
        default_provider=default_provider,
        text_model=(os.getenv("GROQ_MODEL") or DEFAULT_TEXT_MODELS["groq"][0]).strip(),
        hf_text_model=(os.getenv("HF_MODEL") or DEFAULT_TEXT_MODELS["huggingface"][0]).strip(),
        vision_model=(os.getenv("GROQ_VISION_MODEL") or DEFAULT_VISION_MODELS["groq"][0]).strip(),
        stt_model=(os.getenv("GROQ_STT_MODEL") or DEFAULT_STT_MODELS[0]).strip(),
        tts_model=(os.getenv("GROQ_TTS_MODEL") or DEFAULT_TTS_MODELS[0]).strip(),
        tts_voice=(os.getenv("GROQ_TTS_VOICE") or DEFAULT_TTS_VOICES[0]).strip(),
        timeout=_int_env("GROQ_TIMEOUT", 60, 10),
        rate_limit_per_min=_int_env("RATE_LIMIT_PER_MIN", 60, 5),
        max_upload_mb=_int_env("MAX_UPLOAD_MB", 15, 1),
        log_level=(os.getenv("LOG_LEVEL") or "INFO").strip().upper(),
    )


def mask_secret(secret: str) -> str:
    """Safely mask an API key for diagnostic status displays."""
    cleaned = (secret or "").strip()
    if not cleaned:
        return "Not configured"
    if len(cleaned) <= 10:
        return "*" * len(cleaned)
    return f"{cleaned[:6]}...{cleaned[-4:]}"
