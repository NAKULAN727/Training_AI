"""Prompt engineering builder for structured JSON quiz generation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict

BLOOM_LEVELS: Dict[str, str] = {
    "Remember": "Test factual recall, definitions, and core terminology (define, list, identify).",
    "Understand": "Test conceptual comprehension and cause/effect (explain, summarize, classify).",
    "Apply": "Test applying concepts to realistic code or engineering scenarios (implement, solve, predict output).",
    "Analyze": "Test debugging, trade-off comparison, and root-cause analysis (compare, diagnose, differentiate).",
}

DIFFICULTIES = ["Beginner", "Intermediate", "Advanced"]
QUESTION_TYPES = ["Multiple Choice", "True / False", "Mixed"]

JSON_SCHEMA_SPEC = {
    "quiz_title": "string",
    "topic": "string",
    "difficulty": "Beginner | Intermediate | Advanced",
    "bloom_level": "Remember | Understand | Apply | Analyze",
    "questions": [
        {
            "id": 1,
            "type": "multiple_choice | true_false",
            "question": "string",
            "options": ["Option A", "Option B", "Option C", "Option D"],
            "correct_answer": "Must match one element in options verbatim",
            "explanation": "Concise reasoning for why the correct answer is right",
            "concept_tag": "Short subtopic label",
        }
    ],
}

FEW_SHOT_EXAMPLE = {
    "quiz_title": "Python Environment Variables Quick Check",
    "topic": "Python dotenv & Secrets",
    "difficulty": "Beginner",
    "bloom_level": "Understand",
    "questions": [
        {
            "id": 1,
            "type": "multiple_choice",
            "question": "Why should API keys be stored in a .env file instead of hardcoded in Python scripts?",
            "options": [
                "To prevent leaking secrets in source control and allow environment-specific config",
                "Because Python cannot read string variables defined inside .py files",
                "To automatically encrypt network traffic over HTTP",
                "Because .env files compile faster than Python modules",
            ],
            "correct_answer": "To prevent leaking secrets in source control and allow environment-specific config",
            "explanation": "Storing credentials in .env keeps secrets out of Git history and lets each environment supply its own keys.",
            "concept_tag": "Secret Management",
        }
    ],
}


@dataclass(frozen=True)
class EngineeredPrompt:
    """Complete system and user prompts assembled from prompt-engineering blocks."""

    system_prompt: str
    user_prompt: str


def build_quiz_prompts(
    topic: str,
    num_questions: int,
    difficulty: str,
    bloom_level: str,
    question_type: str,
    source_material: str = "",
    include_few_shot: bool = True,
    strict_negative_constraints: bool = True,
) -> EngineeredPrompt:
    """Assemble role framing, Bloom targeting, schema contract, and few-shot blocks."""
    type_rule = {
        "Multiple Choice": "Every question must have type='multiple_choice' with exactly 4 distinct options.",
        "True / False": "Every question must have type='true_false' with options=['True', 'False'].",
        "Mixed": "Include a balanced mix of 'multiple_choice' (4 options) and 'true_false' (options=['True', 'False']).",
    }[question_type]

    # 1. Role & Persona Framing + Output Contract
    system_parts = [
        "ROLE: You are an expert technical assessment designer and JSON data generator.",
        "TASK: Generate high-quality technical quiz questions strictly conforming to the required JSON schema.",
    ]

    if strict_negative_constraints:
        system_parts.append(
            "NEGATIVE CONSTRAINTS:\n"
            "- Output ONLY a single valid JSON object.\n"
            "- Do NOT wrap the JSON in markdown code fences (no ```json).\n"
            "- Do NOT include any commentary, greeting, or explanation outside the JSON.\n"
            "- Every `correct_answer` MUST match one entry in its `options` array verbatim.\n"
            "- Avoid ambiguous 'All of the above' or 'None of the above' options."
        )

    system_prompt = "\n\n".join(system_parts)

    # 2. User Prompt: Cognitive Calibration + Schema + Optional Few-Shot + Context
    user_parts = [
        f"TOPIC: {topic.strip()}",
        f"QUESTION COUNT: Exactly {num_questions} questions (numbered id 1..{num_questions}).",
        f"DIFFICULTY: {difficulty}",
        f"BLOOM'S TAXONOMY LEVEL: {bloom_level} — {BLOOM_LEVELS[bloom_level]}",
        f"QUESTION TYPE RULE: {type_rule}",
        f"REQUIRED JSON SCHEMA:\n{json.dumps(JSON_SCHEMA_SPEC, indent=2)}",
    ]

    if include_few_shot:
        user_parts.append(
            "FEW-SHOT EXAMPLE (follow this exact structure and style):\n"
            f"{json.dumps(FEW_SHOT_EXAMPLE, indent=2)}"
        )

    if source_material.strip():
        user_parts.append(
            "SOURCE MATERIAL (base questions on these notes):\n"
            f"{source_material.strip()}"
        )

    user_parts.append("Return ONLY the valid JSON object now.")
    user_prompt = "\n\n".join(user_parts)

    return EngineeredPrompt(system_prompt=system_prompt, user_prompt=user_prompt)
