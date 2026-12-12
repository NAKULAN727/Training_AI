"""Unified AI Model Service supporting Groq and Hugging Face with retries & token tracking."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from groq import Groq
from huggingface_hub import InferenceClient

from backend.config import (
    DEFAULT_STT_MODELS,
    DEFAULT_TEXT_MODELS,
    DEFAULT_TTS_MODELS,
    DEFAULT_TTS_VOICES,
    DEFAULT_VISION_MODELS,
    RETIRED_GROQ_MODELS,
    PlatformSettings,
    mask_secret,
)
from backend.database import Database

logger = logging.getLogger("multi_agent_platform.ai_model")


class AIConfigurationError(RuntimeError):
    """Raised when a required AI provider API key is missing or invalid."""


@dataclass
class ModelCompletion:
    """Normalized LLM completion payload with token usage and latency."""

    content: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: int = 0


class AIModelService:
    """Centralized AI gateway handling provider routing, retries, and token accounting."""

    def __init__(self, settings: PlatformSettings, db: Database) -> None:
        self.settings = settings
        self.db = db

    def get_runtime_config(self) -> Dict[str, Any]:
        """Merge static `.env` defaults with persisted runtime model selections."""
        stored = self.db.get_all_settings()
        return {
            "default_provider": stored.get("default_provider", self.settings.default_provider),
            "text_model": stored.get("text_model", self.settings.text_model),
            "hf_text_model": stored.get("hf_text_model", self.settings.hf_text_model),
            "vision_model": stored.get("vision_model", self.settings.vision_model),
            "stt_model": stored.get("stt_model", self.settings.stt_model),
            "tts_model": stored.get("tts_model", self.settings.tts_model),
            "tts_voice": stored.get("tts_voice", self.settings.tts_voice),
            "groq_configured": self.settings.groq_configured,
            "hf_configured": self.settings.hf_configured,
            "groq_key_preview": mask_secret(self.settings.groq_api_key),
            "hf_key_preview": mask_secret(self.settings.hf_api_key),
        }

    def update_runtime_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """Persist non-secret model/provider preferences in SQLite."""
        allowed = {
            "default_provider",
            "text_model",
            "hf_text_model",
            "vision_model",
            "stt_model",
            "tts_model",
            "tts_voice",
        }
        for key, value in updates.items():
            if key in allowed and value is not None and str(value).strip():
                self.db.set_setting(key, str(value).strip())
        return self.get_runtime_config()

    def _resolve_provider_and_model(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> tuple[str, str]:
        runtime = self.get_runtime_config()
        chosen_provider = (provider or runtime["default_provider"]).lower()

        # Auto-fallback if requested provider lacks a key while the other has one
        if chosen_provider == "groq" and not self.settings.groq_configured:
            if self.settings.hf_configured and provider is None:
                chosen_provider = "huggingface"
            else:
                raise AIConfigurationError(
                    "GROQ_API_KEY is not configured in .env. Add a valid Groq key starting with 'gsk_'."
                )
        elif chosen_provider == "huggingface" and not self.settings.hf_configured:
            if self.settings.groq_configured and provider is None:
                chosen_provider = "groq"
            else:
                raise AIConfigurationError(
                    "HF_API_KEY is not configured in .env. Add a valid Hugging Face token starting with 'hf_'."
                )

        if model:
            chosen_model = model
        elif chosen_provider == "groq":
            chosen_model = runtime["text_model"]
        else:
            chosen_model = runtime["hf_text_model"]

        return chosen_provider, chosen_model

    @staticmethod
    def _is_retryable(exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(token in msg for token in ("429", "rate limit", "timeout", "temporarily", "502", "503", "504"))

    @staticmethod
    def _is_model_unavailable(exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(
            token in msg
            for token in (
                "model_not_found",
                "model_not_supported",
                "does not exist",
                "not supported by any provider",
                "decommissioned",
                "error code: 404",
            )
        )

    def _fetch_live_groq_models(self) -> List[str]:
        if not self.settings.groq_configured:
            return []
        try:
            req = urllib.request.Request(
                "https://api.groq.com/openai/v1/models",
                headers={
                    "Authorization": f"Bearer {self.settings.groq_api_key}",
                    "Accept": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8")).get("data", [])
            return [m["id"] for m in data if isinstance(m, dict) and m.get("id")]
        except Exception:  # noqa: BLE001
            return []

    def _fetch_live_hf_models(self) -> List[str]:
        if not self.settings.hf_configured:
            return []
        try:
            req = urllib.request.Request(
                "https://router.huggingface.co/v1/models",
                headers={
                    "Authorization": f"Bearer {self.settings.hf_api_key}",
                    "Accept": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8")).get("data", [])
            return [m["id"] for m in data if isinstance(m, dict) and m.get("id")]
        except Exception:  # noqa: BLE001
            return []

    @staticmethod
    def _is_vision_model_id(model_id: str) -> bool:
        low = model_id.lower()
        return any(
            tag in low
            for tag in ("vision", "-vl", "vl-", "qwen3.8", "llama-4", "pixtral", "internvl", "gemma-3", "molmo")
        )

    def _call_text_sync(
        self,
        provider: str,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
    ) -> ModelCompletion:
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            started = time.perf_counter()
            try:
                if provider == "groq":
                    client = Groq(api_key=self.settings.groq_api_key, timeout=self.settings.timeout)
                    kwargs: Dict[str, Any] = {
                        "model": model,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    if json_mode:
                        kwargs["response_format"] = {"type": "json_object"}
                    resp = client.chat.completions.create(**kwargs)
                else:
                    client = InferenceClient(api_key=self.settings.hf_api_key, timeout=self.settings.timeout)
                    resp = client.chat_completion(
                        model=model,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )

                elapsed_ms = int((time.perf_counter() - started) * 1000)
                content = (resp.choices[0].message.content or "").strip()
                usage = getattr(resp, "usage", None)
                prompt_t = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
                comp_t = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
                total_t = int(getattr(usage, "total_tokens", 0) or (prompt_t + comp_t)) if usage else 0
                return ModelCompletion(
                    content=content,
                    provider=provider,
                    model=model,
                    prompt_tokens=prompt_t,
                    completion_tokens=comp_t,
                    total_tokens=total_t,
                    latency_ms=elapsed_ms,
                )
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < 2 and self._is_retryable(exc):
                    backoff = 1.2 * (2 ** attempt)
                    logger.warning("Retrying %s/%s in %.1fs due to: %s", provider, model, backoff, exc)
                    time.sleep(backoff)
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    async def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        provider: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.4,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> ModelCompletion:
        """Async text completion wrapper with retries and token tracking."""
        chosen_provider, chosen_model = self._resolve_provider_and_model(provider, model)
        return await asyncio.to_thread(
            self._call_text_sync,
            chosen_provider,
            chosen_model,
            messages,
            temperature,
            max_tokens,
            json_mode,
        )

    def _build_vision_candidates(self, requested_model: Optional[str]) -> List[Tuple[str, str]]:
        """Build ordered (provider, model) candidates prioritizing live active vision models."""
        candidates: List[Tuple[str, str]] = []
        seen: set[Tuple[str, str]] = set()

        def add(prov: str, mod: str) -> None:
            key = (prov, mod)
            if mod and key not in seen:
                seen.add(key)
                candidates.append(key)

        runtime = self.get_runtime_config()
        preferred = (requested_model or runtime["vision_model"] or "").strip()

        live_groq = self._fetch_live_groq_models()
        live_groq_set = set(live_groq)
        live_hf = self._fetch_live_hf_models()
        live_hf_set = set(live_hf)

        # 1. Try user-configured/requested model first if not known retired
        if preferred and preferred not in RETIRED_GROQ_MODELS:
            if self.settings.groq_configured and (not live_groq_set or preferred in live_groq_set):
                add("groq", preferred)
            if self.settings.hf_configured and (preferred in live_hf_set or preferred in DEFAULT_VISION_MODELS["huggingface"]):
                add("huggingface", preferred)

        # 2. Live Groq vision-capable models
        if self.settings.groq_configured:
            for gm in DEFAULT_VISION_MODELS["groq"]:
                if not live_groq_set or gm in live_groq_set:
                    add("groq", gm)
            for gm in live_groq:
                if self._is_vision_model_id(gm):
                    add("groq", gm)

        # 3. Live Hugging Face vision-capable models (cross-provider automatic failover)
        if self.settings.hf_configured:
            for hm in DEFAULT_VISION_MODELS["huggingface"]:
                if not live_hf_set or hm in live_hf_set:
                    add("huggingface", hm)
            for hm in live_hf:
                if self._is_vision_model_id(hm):
                    add("huggingface", hm)

        return candidates

    async def vision_completion(
        self,
        prompt: str,
        image_inputs: List[Dict[str, str]],
        system_prompt: str = "",
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1400,
        json_mode: bool = False,
    ) -> ModelCompletion:
        """Analyze one or more local images using live Groq or Hugging Face Vision models."""
        if not self.settings.groq_configured and not self.settings.hf_configured:
            raise AIConfigurationError(
                "Vision analysis requires GROQ_API_KEY or HF_API_KEY configured in .env."
            )

        content_parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for img in image_inputs:
            raw_bytes = Path(img["file_path"]).read_bytes()
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            mime = img.get("mime_type") or "image/png"
            content_parts.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{b64}"},
                }
            )

        messages: List[Dict[str, Any]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": content_parts})

        candidates = await asyncio.to_thread(self._build_vision_candidates, model)
        if not candidates:
            raise AIConfigurationError(
                "No vision-capable models were found for your configured Groq/HF keys."
            )

        last_exc: Optional[Exception] = None
        for prov, mod in candidates[:8]:
            try:
                use_json = json_mode and prov == "groq"
                return await asyncio.to_thread(
                    self._call_text_sync,
                    prov,
                    mod,
                    messages,
                    temperature,
                    max_tokens,
                    use_json,
                )
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                low_err = str(exc).lower()
                if self._is_model_unavailable(exc) or any(
                    hint in low_err for hint in ("image", "vision", "multimodal", "bad request", "error code: 400", "422")
                ):
                    logger.warning("Vision candidate %s/%s failed (%s); trying next...", prov, mod, exc)
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    async def transcribe_audio(self, file_path: Path, language: Optional[str] = None) -> Dict[str, Any]:
        """Transcribe an audio file using Groq Whisper."""
        if not self.settings.groq_configured:
            raise AIConfigurationError("Speech-to-text requires GROQ_API_KEY configured in .env.")

        runtime = self.get_runtime_config()
        stt_model = runtime["stt_model"]

        def _run() -> Dict[str, Any]:
            started = time.perf_counter()
            client = Groq(api_key=self.settings.groq_api_key, timeout=self.settings.timeout)
            with open(file_path, "rb") as audio_fh:
                kwargs: Dict[str, Any] = {
                    "file": (file_path.name, audio_fh.read()),
                    "model": stt_model,
                    "response_format": "verbose_json",
                }
                if language:
                    kwargs["language"] = language
                resp = client.audio.transcriptions.create(**kwargs)
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            text = getattr(resp, "text", "") or ""
            return {
                "text": text.strip(),
                "model": stt_model,
                "language": getattr(resp, "language", language or "auto"),
                "duration_sec": getattr(resp, "duration", None),
                "latency_ms": elapsed_ms,
            }

        return await asyncio.to_thread(_run)

    async def synthesize_speech(
        self,
        text: str,
        output_path: Path,
        voice: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate WAV speech audio using Groq Orpheus TTS."""
        if not self.settings.groq_configured:
            raise AIConfigurationError("Text-to-speech requires GROQ_API_KEY configured in .env.")

        runtime = self.get_runtime_config()
        tts_model = runtime["tts_model"]
        chosen_voice = voice or runtime["tts_voice"]
        trimmed_text = text.strip()[:3500]

        def _run() -> Dict[str, Any]:
            started = time.perf_counter()
            client = Groq(api_key=self.settings.groq_api_key, timeout=self.settings.timeout)
            response = client.audio.speech.create(
                model=tts_model,
                voice=chosen_voice,
                input=trimmed_text,
                response_format="wav",
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            response.write_to_file(str(output_path))
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return {
                "file_path": str(output_path),
                "model": tts_model,
                "voice": chosen_voice,
                "size_bytes": output_path.stat().st_size,
                "latency_ms": elapsed_ms,
            }

        return await asyncio.to_thread(_run)

    def list_available_models(self) -> Dict[str, Any]:
        """Return live Groq / HF model catalogs combined with curated defaults."""
        groq_models = list(DEFAULT_TEXT_MODELS["groq"])
        hf_models = list(DEFAULT_TEXT_MODELS["huggingface"])
        vision_models: List[str] = []

        live_groq = self._fetch_live_groq_models()
        if live_groq:
            text_live = [
                m for m in live_groq
                if not any(x in m.lower() for x in ("whisper", "guard", "tts", "orpheus"))
            ]
            if text_live:
                groq_models = list(dict.fromkeys([m for m in groq_models if m in text_live] + sorted(text_live)))
            vision_models.extend(m for m in live_groq if self._is_vision_model_id(m))

        live_hf = self._fetch_live_hf_models()
        if live_hf:
            hf_models = list(dict.fromkeys([m for m in hf_models if m in live_hf] + sorted(live_hf[:40])))
            vision_models.extend(m for m in live_hf if self._is_vision_model_id(m))

        vision_models = list(dict.fromkeys(vision_models + DEFAULT_VISION_MODELS["groq"] + DEFAULT_VISION_MODELS["huggingface"]))

        return {
            "groq_text": groq_models,
            "huggingface_text": hf_models,
            "vision": vision_models,
            "stt": DEFAULT_STT_MODELS,
            "tts": DEFAULT_TTS_MODELS,
            "tts_voices": DEFAULT_TTS_VOICES,
        }
