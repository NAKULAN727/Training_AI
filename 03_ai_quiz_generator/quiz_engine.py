"""JSON extraction, Pydantic schema validation, and Hugging Face quiz generation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import List, Literal, Optional

from huggingface_hub import InferenceClient
from pydantic import BaseModel, Field, ValidationError, model_validator

from prompt_builder import EngineeredPrompt


class QuizQuestion(BaseModel):
    """Schema for a single validated quiz question."""

    id: int = Field(..., ge=1)
    type: Literal["multiple_choice", "true_false"]
    question: str = Field(..., min_length=5)
    options: List[str] = Field(..., min_length=2)
    correct_answer: str = Field(..., min_length=1)
    explanation: str = Field(..., min_length=5)
    concept_tag: str = Field(default="General")

    @model_validator(mode="after")
    def validate_options_and_answer(self) -> "QuizQuestion":
        """Ensure correct_answer matches an available option."""
        cleaned_options = [opt.strip() for opt in self.options if opt.strip()]
        self.options = cleaned_options
        self.correct_answer = self.correct_answer.strip()

        if self.type == "true_false" and len(self.options) != 2:
            self.options = ["True", "False"]

        if self.correct_answer not in self.options:
            # Attempt case-insensitive match before raising validation error
            lower_map = {opt.lower(): opt for opt in self.options}
            if self.correct_answer.lower() in lower_map:
                self.correct_answer = lower_map[self.correct_answer.lower()]
            else:
                raise ValueError(
                    f"Question {self.id}: correct_answer '{self.correct_answer}' "
                    f"must match one of options {self.options}"
                )
        return self


class QuizOutput(BaseModel):
    """Top-level validated JSON contract for the generated quiz."""

    quiz_title: str = Field(..., min_length=3)
    topic: str = Field(..., min_length=2)
    difficulty: str
    bloom_level: str
    questions: List[QuizQuestion] = Field(..., min_length=1)


@dataclass
class QuizGenerationResult:
    """Container holding the validated quiz, raw JSON string, and repair metadata."""

    quiz: QuizOutput
    raw_response: str
    validated_json: str
    attempts: int
    repaired: bool
    prompts: EngineeredPrompt


def extract_json_text(raw_text: str) -> str:
    """Strip markdown code fences and isolate the outermost JSON object."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def parse_and_validate_quiz(raw_text: str) -> QuizOutput:
    """Parse raw LLM output and validate strictly against QuizOutput schema."""
    json_slice = extract_json_text(raw_text)
    data = json.loads(json_slice)
    return QuizOutput.model_validate(data)


def generate_quiz(
    api_key: str,
    model: str,
    prompts: EngineeredPrompt,
    temperature: float = 0.2,
    max_tokens: int = 1600,
    timeout: int = 60,
    auto_repair: bool = True,
) -> QuizGenerationResult:
    """Generate a quiz via Hugging Face and validate its JSON structure."""
    client = InferenceClient(api_key=api_key, timeout=timeout)

    messages = [
        {"role": "system", "content": prompts.system_prompt},
        {"role": "user", "content": prompts.user_prompt},
    ]

    response = client.chat_completion(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    raw_text = (response.choices[0].message.content or "").strip()

    last_error: Optional[Exception] = None
    try:
        quiz = parse_and_validate_quiz(raw_text)
        return QuizGenerationResult(
            quiz=quiz,
            raw_response=raw_text,
            validated_json=quiz.model_dump_json(indent=2),
            attempts=1,
            repaired=False,
            prompts=prompts,
        )
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        last_error = exc

    if not auto_repair:
        raise ValueError(f"Model output failed JSON validation: {last_error}")

    # Self-correction pass: feed exact schema error back to the model
    repair_messages = messages + [
        {"role": "assistant", "content": raw_text},
        {
            "role": "user",
            "content": (
                "Your previous output failed JSON schema validation with this error:\n"
                f"{last_error}\n\n"
                "Fix the JSON so it strictly matches the schema and every `correct_answer` "
                "matches an element in `options` verbatim. Output ONLY valid JSON."
            ),
        },
    ]
    repair_resp = client.chat_completion(
        model=model,
        messages=repair_messages,
        temperature=0.1,
        max_tokens=max_tokens,
    )
    repaired_text = (repair_resp.choices[0].message.content or "").strip()
    quiz = parse_and_validate_quiz(repaired_text)

    return QuizGenerationResult(
        quiz=quiz,
        raw_response=repaired_text,
        validated_json=quiz.model_dump_json(indent=2),
        attempts=2,
        repaired=True,
        prompts=prompts,
    )
