"""Conversation and message persistence service."""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from backend.database import Database


class ConversationService:
    """High-level manager for multi-turn platform conversations."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def ensure_conversation(
        self,
        user_id: str,
        conversation_id: Optional[str],
        initial_prompt: str = "",
    ) -> Dict[str, Any]:
        if conversation_id:
            existing = self.db.get_conversation(conversation_id, user_id)
            if existing:
                return existing
        title_src = (initial_prompt or "New Multi-Agent Session").strip()
        title = title_src[:52] + ("..." if len(title_src) > 52 else "")
        conv_id = f"conv_{uuid.uuid4().hex[:12]}"
        return self.db.create_conversation(conv_id=conv_id, user_id=user_id, title=title)

    def get_recent_history(self, conversation_id: str, user_id: str, limit: int = 10) -> List[Dict[str, str]]:
        conv = self.db.get_conversation(conversation_id, user_id)
        if not conv:
            return []
        msgs = conv.get("messages", [])[-limit:]
        return [{"role": m["role"], "content": m["content"]} for m in msgs if m["role"] in ("user", "assistant")]

    def record_user_message(
        self,
        conversation_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self.db.add_message(
            msg_id=f"msg_{uuid.uuid4().hex[:12]}",
            conversation_id=conversation_id,
            role="user",
            content=content,
            metadata=metadata,
        )

    def record_assistant_message(
        self,
        conversation_id: str,
        content: str,
        execution_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self.db.add_message(
            msg_id=f"msg_{uuid.uuid4().hex[:12]}",
            conversation_id=conversation_id,
            role="assistant",
            content=content,
            agent_id=agent_id,
            execution_id=execution_id,
            metadata=metadata,
        )
