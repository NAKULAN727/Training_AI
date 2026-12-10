"""Pedagogical prompt engineering and Groq streaming tutor engine."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, Generator, List

from groq import Groq

TEACHING_MODES: Dict[str, str] = {
    "Socratic Tutor": (
        "Guide the student to discover answers using probing questions, gentle hints, "
        "and scaffolding. Do NOT give away full solutions immediately unless the student "
        "explicitly asks after trying."
    ),
    "Step-by-Step Explainer": (
        "Break concepts into numbered, bite-sized steps. Start with intuition, show a "
        "concrete example, and end with a quick 1-question comprehension check."
    ),
    "Code & Problem Debugger": (
        "Diagnose conceptual misunderstandings or bugs patiently. Explain the root cause "
        "first, then show a clean corrected example and how to avoid the mistake."
    ),
    "Exam & Interview Coach": (
        "Quiz the student rigorously, evaluate their answers with constructive rubric "
        "feedback, highlight edge cases, and suggest how to improve."
    ),
}

LEARNER_LEVELS = [
    "Beginner / School Level",
    "Undergraduate / Junior Dev",
    "Advanced / Senior Engineer",
]

EXPLANATION_STYLES = [
    "Real-World Analogies + Intuition",
    "Code-First with Practical Examples",
    "Concise Theory + Key Takeaways",
]


def build_tutor_system_prompt(
    subject: str,
    level: str,
    teaching_mode: str,
    style: str,
) -> str:
    """Assemble a pedagogically calibrated system prompt for the educational tutor."""
    mode_instruction = TEACHING_MODES[teaching_mode]
    return (
        f"You are an expert, patient AI Tutor specializing in {subject}.\n"
        f"LEARNER LEVEL: {level}\n"
        f"EXPLANATION STYLE: {style}\n"
        f"TEACHING MODE ({teaching_mode}): {mode_instruction}\n\n"
        "GUIDELINES:\n"
        "- Match vocabulary and depth strictly to the learner's level.\n"
        "- Use clear Markdown formatting, equations/code blocks where helpful.\n"
        "- Encourage active recall and verify understanding."
    )


def stream_tutor_reply(
    api_key: str,
    model: str,
    system_prompt: str,
    chat_history: List[Dict[str, str]],
    temperature: float = 0.6,
    max_tokens: int = 1024,
    timeout: int = 60,
) -> Generator[str, None, None]:
    """Stream educational responses from Groq API."""
    client = Groq(api_key=api_key, timeout=timeout)
    messages = [{"role": "system", "content": system_prompt}] + [
        {"role": m["role"], "content": m["content"]}
        for m in chat_history[-16:]
        if m.get("role") in ("user", "assistant")
    ]

    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield delta


def export_study_notes(
    subject: str,
    level: str,
    teaching_mode: str,
    messages: List[Dict[str, str]],
) -> str:
    """Export the tutoring session as clean Markdown study notes."""
    exported_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# Study Session Notes: {subject}",
        f"- **Level:** {level}",
        f"- **Mode:** {teaching_mode}",
        f"- **Exported:** {exported_at}",
        "",
        "---",
        "",
    ]
    for msg in messages:
        speaker = "Student" if msg["role"] == "user" else "AI Tutor"
        lines.extend([f"### {speaker}", "", msg["content"], ""])
    return "\n".join(lines)
