"""Vision & OCR image processing service returning structured JSON analysis."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from backend.services.ai_model_service import AIModelService


class ImageProcessingService:
    """Runs visual QA, object recognition, and OCR over uploaded images."""

    def __init__(self, ai_service: AIModelService) -> None:
        self.ai_service = ai_service

    @staticmethod
    def _extract_json(raw: str) -> Dict[str, Any]:
        text = raw.strip()
        fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
        if fence:
            text = fence.group(1).strip()
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                pass
        return {"answer": raw.strip(), "summary": raw.strip(), "extracted_text": "", "detected_objects": []}

    async def analyze_images(
        self,
        images: List[Dict[str, Any]],
        prompt: str,
        task_mode: str = "general",
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Analyze one or more validated image records and return structured JSON."""
        if not images:
            raise ValueError("At least one image must be provided for visual analysis.")

        mode_hint = {
            "ocr": "Prioritize exhaustive, verbatim OCR transcription of every visible word, label, and number.",
            "objects": "Identify all visible objects, UI elements, people, charts, and spatial relationships.",
            "general": "Provide a thorough visual interpretation, answer the user's question, and extract any visible text.",
        }.get(task_mode, "Analyze the image thoroughly and answer the prompt.")

        system_prompt = (
            "You are an expert Computer Vision & OCR Analyst. Output ONLY valid JSON with keys:\n"
            "{\n"
            '  "summary": "High-level description of what is happening across the image(s)",\n'
            '  "answer": "Direct, detailed answer to the user prompt",\n'
            '  "extracted_text": "All OCR text visible in the image(s), verbatim",\n'
            '  "detected_objects": ["object1", "object2"],\n'
            '  "insights": ["key visual finding 1", "key visual finding 2"]\n'
            "}"
        )

        full_prompt = (
            f"TASK MODE: {task_mode.upper()} — {mode_hint}\n"
            f"USER QUESTION: {prompt.strip() or 'Describe what is happening in this image and extract any text.'}\n"
            f"IMAGE COUNT: {len(images)}"
        )

        completion = await self.ai_service.vision_completion(
            prompt=full_prompt,
            image_inputs=images,
            system_prompt=system_prompt,
            model=model,
            temperature=0.2,
            max_tokens=1400,
            json_mode=True,
        )
        parsed = self._extract_json(completion.content)
        return {
            "summary": parsed.get("summary", ""),
            "answer": parsed.get("answer", completion.content),
            "extracted_text": parsed.get("extracted_text", ""),
            "detected_objects": parsed.get("detected_objects", []),
            "insights": parsed.get("insights", []),
            "provider": completion.provider,
            "model": completion.model,
            "prompt_tokens": completion.prompt_tokens,
            "completion_tokens": completion.completion_tokens,
            "total_tokens": completion.total_tokens,
            "latency_ms": completion.latency_ms,
            "images": [
                {
                    "id": img["id"],
                    "name": img["original_name"],
                    "width": img.get("metadata", {}).get("width"),
                    "height": img.get("metadata", {}).get("height"),
                }
                for img in images
            ],
        }
