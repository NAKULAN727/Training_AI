"""Conversation history management and Hugging Face streaming chat engine."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Generator, List, Optional

from huggingface_hub import InferenceClient

HISTORY_DIR = Path(__file__).resolve().parent / "history"

PERSONAS: Dict[str, str] = {
    "Technical Mentor": (
        "You are an expert software and AI engineering mentor. Explain concepts "
        "clearly with practical examples, clean formatting, and concise accuracy."
    ),
    "Code Reviewer": (
        "You are a senior Python code reviewer. Focus on correctness, edge cases, "
        "readability, security, and idiomatic improvements."
    ),
    "Concise Assistant": (
        "You are a helpful, direct AI assistant. Give crisp, structured answers "
        "without unnecessary fluff."
    ),
}


def utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def build_api_messages(
    history: List[Dict[str, str]],
    system_prompt: str,
    window_turns: int,
) -> List[Dict[str, str]]:
    """Construct the API payload using a sliding window of recent conversation turns.

    A turn is a user+assistant pair (2 messages). Keeping a bounded window prevents
    exceeding model context limits while preserving full history in the UI.
    """
    max_messages = max(1, window_turns) * 2
    recent_messages = history[-max_messages:]

    payload: List[Dict[str, str]] = []
    if system_prompt.strip():
        payload.append({"role": "system", "content": system_prompt.strip()})

    for msg in recent_messages:
        if msg.get("role") in ("user", "assistant") and msg.get("content"):
            payload.append({"role": msg["role"], "content": msg["content"]})

    return payload


def stream_chat_reply(
    api_key: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.7,
    max_tokens: int = 512,
    timeout: int = 60,
) -> Generator[str, None, None]:
    """Stream tokens from Hugging Face InferenceClient chat_completion."""
    client = InferenceClient(api_key=api_key, timeout=timeout)
    stream = client.chat_completion(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        content = getattr(delta, "content", None)
        if content:
            yield content


def _sanitize_filename(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    return slug or f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def save_conversation(
    session_name: str,
    model: str,
    persona: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
) -> Path:
    """Persist conversation history and metadata as a JSON file."""
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = _sanitize_filename(session_name)
    file_path = HISTORY_DIR / f"{safe_name}.json"
    payload = {
        "session_name": session_name.strip() or safe_name,
        "saved_at": utc_timestamp(),
        "model": model,
        "persona": persona,
        "system_prompt": system_prompt,
        "message_count": len(messages),
        "messages": messages,
    }
    file_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return file_path


def list_saved_conversations() -> List[Path]:
    """Return saved conversation JSON files sorted newest first."""
    if not HISTORY_DIR.exists():
        return []
    return sorted(
        HISTORY_DIR.glob("*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def load_conversation(file_path: Path) -> Optional[dict]:
    """Load a saved conversation JSON file."""
    if not file_path.exists():
        return None
    return json.loads(file_path.read_text(encoding="utf-8"))


def delete_conversation(file_path: Path) -> None:
    """Delete a saved conversation file if it exists."""
    if file_path.exists():
        file_path.unlink()


def export_markdown(
    session_name: str,
    model: str,
    messages: List[Dict[str, str]],
) -> str:
    """Format conversation history as a clean Markdown transcript."""
    lines = [
        f"# {session_name or 'AI Chatbot Transcript'}",
        f"- **Model:** `{model}`",
        f"- **Exported:** {utc_timestamp()}",
        f"- **Messages:** {len(messages)}",
        "",
        "---",
        "",
    ]
    for msg in messages:
        speaker = "User" if msg["role"] == "user" else "Assistant"
        ts = msg.get("timestamp", "")
        header = f"### {speaker}" + (f" ({ts})" if ts else "")
        lines.extend([header, "", msg["content"], ""])
    return "\n".join(lines)
