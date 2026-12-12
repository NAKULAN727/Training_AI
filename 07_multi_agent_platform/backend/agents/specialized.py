"""Implementations of the 7 specialized AI agents."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from backend.agents.base import AgentContext, AgentResult, BaseAgent
from backend.config import DEFAULT_TEXT_MODELS, DEFAULT_VISION_MODELS
from backend.services.ai_model_service import AIModelService
from backend.services.data_service import DataAnalysisService
from backend.services.image_service import ImageProcessingService
from backend.services.research_service import ResearchService
from backend.services.voice_service import VoiceProcessingService


def _build_chat_messages(
    system_prompt: str,
    user_prompt: str,
    ctx: AgentContext,
) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for msg in ctx.history[-8:]:
        messages.append({"role": msg["role"], "content": msg["content"]})

    prior_block = ctx.format_prior_context()
    if prior_block:
        combined = (
            f"USER REQUEST:\n{user_prompt}\n\n"
            f"UPSTREAM AGENT FINDINGS (use this context directly):\n{prior_block}"
        )
    else:
        combined = user_prompt
    messages.append({"role": "user", "content": combined})
    return messages


class ResearchAgent(BaseAgent):
    """Performs live web research, fact extraction, and structured report generation."""

    default_config = {
        "agent_id": "research",
        "name": "Research Agent",
        "description": "Live web research, fact extraction, source-cited summaries, and structured reports.",
        "icon": "globe",
        "category": "Intelligence",
        "enabled": True,
        "provider": "groq",
        "model": DEFAULT_TEXT_MODELS["groq"][0],
        "temperature": 0.3,
        "max_tokens": 1400,
        "capabilities": ["Web Search", "Fact Extraction", "Structured Reports", "Citation Synthesis"],
        "system_prompt": (
            "You are a Senior Research Analyst. Synthesize retrieved web sources and any upstream "
            "agent findings into a well-structured, factual research report with Key Findings, "
            "Detailed Analysis, and Cited Sources. Never fabricate citations."
        ),
    }

    def __init__(self, ai_service: AIModelService, research_service: ResearchService) -> None:
        self.ai = ai_service
        self.research = research_service

    async def run(self, ctx: AgentContext, runtime_cfg: Dict[str, Any]) -> AgentResult:
        # Derive search query from prompt + extracted upstream OCR/transcript if present
        search_terms = ctx.prompt.strip()
        for prev in ctx.prior_outputs:
            extracted = prev.structured.get("extracted_text") or prev.structured.get("transcript")
            if extracted:
                search_terms = f"{search_terms} {str(extracted)[:180]}".strip()
                break

        sources = await self.research.search_web(search_terms[:220], max_results=5)
        sources_text = (
            "\n".join(
                f"[{idx}] {s['title']} ({s['url']}): {s['snippet']}"
                for idx, s in enumerate(sources, start=1)
            )
            if sources
            else "No live web search results were returned; rely on provided context and verified knowledge."
        )

        prompt_with_sources = (
            f"RESEARCH TOPIC / REQUEST:\n{ctx.prompt}\n\n"
            f"LIVE WEB SOURCES:\n{sources_text}"
        )
        messages = _build_chat_messages(runtime_cfg["system_prompt"], prompt_with_sources, ctx)
        comp = await self.ai.chat_completion(
            messages=messages,
            provider=runtime_cfg["provider"],
            model=runtime_cfg["model"],
            temperature=runtime_cfg["temperature"],
            max_tokens=runtime_cfg["max_tokens"],
        )
        return AgentResult(
            agent_id=runtime_cfg["agent_id"],
            agent_name=runtime_cfg["name"],
            status="completed",
            output_text=comp.content,
            structured={"sources": sources, "provider": comp.provider, "model": comp.model},
            prompt_tokens=comp.prompt_tokens,
            completion_tokens=comp.completion_tokens,
            total_tokens=comp.total_tokens,
            duration_ms=comp.latency_ms,
        )


class CodingAgent(BaseAgent):
    """Generates clean code, diagnoses bugs, and optimizes algorithms."""

    default_config = {
        "agent_id": "coding",
        "name": "Coding Agent",
        "description": "Code generation, debugging, error root-cause analysis, and performance optimization.",
        "icon": "code",
        "category": "Engineering",
        "enabled": True,
        "provider": "groq",
        "model": DEFAULT_TEXT_MODELS["groq"][0],
        "temperature": 0.2,
        "max_tokens": 1600,
        "capabilities": ["Code Generation", "Debugging", "Refactoring", "Complexity Optimization"],
        "system_prompt": (
            "You are a Principal Software Engineer. Provide production-ready, well-typed code, "
            "clear debugging root-cause explanations, and concrete optimization advice with fenced code blocks."
        ),
    }

    def __init__(self, ai_service: AIModelService) -> None:
        self.ai = ai_service

    async def run(self, ctx: AgentContext, runtime_cfg: Dict[str, Any]) -> AgentResult:
        messages = _build_chat_messages(runtime_cfg["system_prompt"], ctx.prompt, ctx)
        comp = await self.ai.chat_completion(
            messages=messages,
            provider=runtime_cfg["provider"],
            model=runtime_cfg["model"],
            temperature=runtime_cfg["temperature"],
            max_tokens=runtime_cfg["max_tokens"],
        )
        return AgentResult(
            agent_id=runtime_cfg["agent_id"],
            agent_name=runtime_cfg["name"],
            status="completed",
            output_text=comp.content,
            structured={"provider": comp.provider, "model": comp.model},
            prompt_tokens=comp.prompt_tokens,
            completion_tokens=comp.completion_tokens,
            total_tokens=comp.total_tokens,
            duration_ms=comp.latency_ms,
        )


class ImageProcessingAgent(BaseAgent):
    """Analyzes uploaded images for visual QA, object detection, and OCR extraction."""

    default_config = {
        "agent_id": "image",
        "name": "Image Processing Agent",
        "description": "Visual analysis, OCR text extraction, object recognition, and image-based Q&A.",
        "icon": "image",
        "category": "Multimodal",
        "enabled": True,
        "provider": "groq",
        "model": DEFAULT_VISION_MODELS["groq"][0],
        "temperature": 0.2,
        "max_tokens": 1400,
        "capabilities": ["Visual Q&A", "OCR Extraction", "Object Detection", "Multi-Image Analysis"],
        "system_prompt": (
            "You are a Vision & OCR Specialist. Inspect uploaded images accurately, extract all "
            "visible text verbatim, list key objects, and answer visual questions clearly."
        ),
    }

    def __init__(self, image_service: ImageProcessingService) -> None:
        self.image_service = image_service

    async def run(self, ctx: AgentContext, runtime_cfg: Dict[str, Any]) -> AgentResult:
        images = ctx.files_by_category("image")
        if not images:
            raise ValueError(
                "Image Processing Agent requires at least one uploaded image (.png, .jpg, .webp)."
            )

        task_mode = str(ctx.options.get("image_mode", "general"))
        analysis = await self.image_service.analyze_images(
            images=images,
            prompt=ctx.prompt,
            task_mode=task_mode,
            model=runtime_cfg["model"],
        )

        objects_str = ", ".join(analysis.get("detected_objects", [])) or "None listed"
        ocr_text = analysis.get("extracted_text", "").strip()
        insights_md = "\n".join(f"- {item}" for item in analysis.get("insights", []))

        parts = [
            f"**Visual Summary:** {analysis.get('summary', '')}",
            f"**Answer:** {analysis.get('answer', '')}",
            f"**Detected Objects:** {objects_str}",
        ]
        if ocr_text:
            parts.append(f"**Extracted Text (OCR):**\n```\n{ocr_text}\n```")
        if insights_md:
            parts.append(f"**Visual Insights:**\n{insights_md}")

        return AgentResult(
            agent_id=runtime_cfg["agent_id"],
            agent_name=runtime_cfg["name"],
            status="completed",
            output_text="\n\n".join(parts),
            structured=analysis,
            prompt_tokens=analysis.get("prompt_tokens", 0),
            completion_tokens=analysis.get("completion_tokens", 0),
            total_tokens=analysis.get("total_tokens", 0),
            duration_ms=analysis.get("latency_ms", 0),
        )


class VoiceProcessingAgent(BaseAgent):
    """Handles Whisper STT transcription, voice command interpretation, and Orpheus TTS."""

    default_config = {
        "agent_id": "voice",
        "name": "Voice Processing Agent",
        "description": "Speech-to-text transcription, voice command processing, audio summary, and TTS.",
        "icon": "mic",
        "category": "Multimodal",
        "enabled": True,
        "provider": "groq",
        "model": DEFAULT_TEXT_MODELS["groq"][0],
        "temperature": 0.4,
        "max_tokens": 1000,
        "capabilities": ["Speech-to-Text", "Voice Commands", "Audio Summarization", "Text-to-Speech"],
        "system_prompt": (
            "You are a Voice Interaction Specialist. Process speech transcripts accurately, "
            "recognize user voice commands or intents, and produce clear, natural spoken-friendly responses."
        ),
    }

    def __init__(self, ai_service: AIModelService, voice_service: VoiceProcessingService) -> None:
        self.ai = ai_service
        self.voice = voice_service

    async def run(self, ctx: AgentContext, runtime_cfg: Dict[str, Any]) -> AgentResult:
        audio_files = ctx.files_by_category("audio")
        transcript_info: Dict[str, Any] = {}
        effective_prompt = ctx.prompt.strip()
        total_latency = 0

        if audio_files:
            transcript_info = await self.voice.transcribe_file(
                audio_files[0],
                language=ctx.options.get("voice_language"),
            )
            total_latency += int(transcript_info.get("latency_ms", 0))
            transcript_text = transcript_info.get("text", "")
            effective_prompt = (
                f"TRANSCRIBED AUDIO ({audio_files[0]['original_name']}):\n\"{transcript_text}\"\n\n"
                f"USER INSTRUCTION:\n{effective_prompt or 'Respond to the spoken command and summarize the audio.'}"
            )
        elif not effective_prompt and not ctx.prior_outputs:
            raise ValueError("Voice Processing Agent requires an audio recording/file or text prompt.")

        messages = _build_chat_messages(
            runtime_cfg["system_prompt"],
            effective_prompt or "Convert the upstream findings into a clear spoken briefing.",
            ctx,
        )
        comp = await self.ai.chat_completion(
            messages=messages,
            provider=runtime_cfg["provider"],
            model=runtime_cfg["model"],
            temperature=runtime_cfg["temperature"],
            max_tokens=runtime_cfg["max_tokens"],
        )
        total_latency += comp.latency_ms

        tts_info: Dict[str, Any] = {}
        tts_warning: str | None = None
        if ctx.options.get("generate_tts", False):
            try:
                tts_info = await self.voice.synthesize_to_file(
                    user_id=ctx.user_id,
                    text=comp.content,
                    voice=ctx.options.get("tts_voice"),
                )
                total_latency += int(tts_info.get("latency_ms", 0))
            except Exception as exc:  # noqa: BLE001
                tts_warning = f"TTS audio generation skipped: {exc}"

        lines = []
        if transcript_info:
            lines.append(f"**Audio Transcript:** {transcript_info.get('text', '')}")
        lines.append(comp.content)
        if tts_warning:
            lines.append(f"_{tts_warning}_")

        structured: Dict[str, Any] = {
            "transcript": transcript_info.get("text", ""),
            "transcription_meta": transcript_info,
            "tts": tts_info,
        }
        if tts_warning:
            structured["tts_warning"] = tts_warning

        return AgentResult(
            agent_id=runtime_cfg["agent_id"],
            agent_name=runtime_cfg["name"],
            status="completed",
            output_text="\n\n".join(lines),
            structured=structured,
            prompt_tokens=comp.prompt_tokens,
            completion_tokens=comp.completion_tokens,
            total_tokens=comp.total_tokens,
            duration_ms=total_latency,
        )


class DataAnalysisAgent(BaseAgent):
    """Profiles CSV/JSON datasets with pandas/numpy and synthesizes actionable insights."""

    default_config = {
        "agent_id": "data",
        "name": "Data Analysis Agent",
        "description": "CSV/JSON dataset profiling, descriptive statistics, correlations, and chart specs.",
        "icon": "bar-chart",
        "category": "Analytics",
        "enabled": True,
        "provider": "groq",
        "model": DEFAULT_TEXT_MODELS["groq"][0],
        "temperature": 0.25,
        "max_tokens": 1400,
        "capabilities": ["CSV Processing", "Statistical Profiling", "Correlation Analysis", "Chart Specs"],
        "system_prompt": (
            "You are a Lead Data Scientist. Interpret the exact computed dataset statistics "
            "provided below, surface trends, anomalies, correlations, and concrete recommendations. "
            "Cite only numbers present in the computed profile."
        ),
    }

    def __init__(self, ai_service: AIModelService, data_service: DataAnalysisService) -> None:
        self.ai = ai_service
        self.data = data_service

    async def run(self, ctx: AgentContext, runtime_cfg: Dict[str, Any]) -> AgentResult:
        data_files = ctx.files_by_category("data")
        inline_csv = ctx.inline_csv.strip()

        profile: Dict[str, Any] = {}
        if data_files:
            profile = self.data.profile_dataset(file_path=data_files[0]["file_path"])
        elif inline_csv:
            profile = self.data.profile_dataset(inline_csv=inline_csv)
        else:
            # Allow answering analytical questions from upstream agents if no file attached
            prior = ctx.format_prior_context()
            if not prior:
                raise ValueError(
                    "Data Analysis Agent requires an uploaded CSV/JSON dataset or inline CSV data."
                )

        if profile:
            user_prompt = (
                f"ANALYSIS REQUEST:\n{ctx.prompt}\n\n"
                f"COMPUTED DATASET PROFILE (pandas/numpy):\n{json.dumps(profile, indent=2)[:7000]}"
            )
        else:
            user_prompt = f"ANALYSIS REQUEST:\n{ctx.prompt}"

        messages = _build_chat_messages(runtime_cfg["system_prompt"], user_prompt, ctx)
        comp = await self.ai.chat_completion(
            messages=messages,
            provider=runtime_cfg["provider"],
            model=runtime_cfg["model"],
            temperature=runtime_cfg["temperature"],
            max_tokens=runtime_cfg["max_tokens"],
        )

        return AgentResult(
            agent_id=runtime_cfg["agent_id"],
            agent_name=runtime_cfg["name"],
            status="completed",
            output_text=comp.content,
            structured={"dataset_profile": profile, "charts": profile.get("charts", [])},
            prompt_tokens=comp.prompt_tokens,
            completion_tokens=comp.completion_tokens,
            total_tokens=comp.total_tokens,
            duration_ms=comp.latency_ms,
        )


class WritingAgent(BaseAgent):
    """Crafts executive summaries, articles, documentation, and refined prose."""

    default_config = {
        "agent_id": "writing",
        "name": "Writing Agent",
        "description": "Content creation, document summarization, executive briefs, and editorial polish.",
        "icon": "pen",
        "category": "Content",
        "enabled": True,
        "provider": "groq",
        "model": DEFAULT_TEXT_MODELS["groq"][0],
        "temperature": 0.65,
        "max_tokens": 1500,
        "capabilities": ["Content Generation", "Executive Summaries", "Copy Editing", "Structured Docs"],
        "system_prompt": (
            "You are an Expert Technical Writer & Editor. Produce clear, engaging, well-structured "
            "summaries, reports, or polished prose tailored to the user's request and any upstream research."
        ),
    }

    def __init__(self, ai_service: AIModelService) -> None:
        self.ai = ai_service

    async def run(self, ctx: AgentContext, runtime_cfg: Dict[str, Any]) -> AgentResult:
        messages = _build_chat_messages(runtime_cfg["system_prompt"], ctx.prompt, ctx)
        comp = await self.ai.chat_completion(
            messages=messages,
            provider=runtime_cfg["provider"],
            model=runtime_cfg["model"],
            temperature=runtime_cfg["temperature"],
            max_tokens=runtime_cfg["max_tokens"],
        )
        return AgentResult(
            agent_id=runtime_cfg["agent_id"],
            agent_name=runtime_cfg["name"],
            status="completed",
            output_text=comp.content,
            structured={"provider": comp.provider, "model": comp.model},
            prompt_tokens=comp.prompt_tokens,
            completion_tokens=comp.completion_tokens,
            total_tokens=comp.total_tokens,
            duration_ms=comp.latency_ms,
        )


class GeneralAIAgent(BaseAgent):
    """Handles general reasoning, brainstorming, and multi-turn conversational assistance."""

    default_config = {
        "agent_id": "general",
        "name": "General AI Agent",
        "description": "General-purpose conversations, logical reasoning, Q&A, and task guidance.",
        "icon": "sparkles",
        "category": "Assistant",
        "enabled": True,
        "provider": "groq",
        "model": DEFAULT_TEXT_MODELS["groq"][0],
        "temperature": 0.6,
        "max_tokens": 1200,
        "capabilities": ["General Q&A", "Reasoning", "Brainstorming", "Conversational Help"],
        "system_prompt": (
            "You are a helpful, accurate General AI Assistant. Provide clear, direct reasoning "
            "and practical answers."
        ),
    }

    def __init__(self, ai_service: AIModelService) -> None:
        self.ai = ai_service

    async def run(self, ctx: AgentContext, runtime_cfg: Dict[str, Any]) -> AgentResult:
        messages = _build_chat_messages(runtime_cfg["system_prompt"], ctx.prompt, ctx)
        comp = await self.ai.chat_completion(
            messages=messages,
            provider=runtime_cfg["provider"],
            model=runtime_cfg["model"],
            temperature=runtime_cfg["temperature"],
            max_tokens=runtime_cfg["max_tokens"],
        )
        return AgentResult(
            agent_id=runtime_cfg["agent_id"],
            agent_name=runtime_cfg["name"],
            status="completed",
            output_text=comp.content,
            structured={"provider": comp.provider, "model": comp.model},
            prompt_tokens=comp.prompt_tokens,
            completion_tokens=comp.completion_tokens,
            total_tokens=comp.total_tokens,
            duration_ms=comp.latency_ms,
        )
