"""SQLite database layer with schemas and CRUD helpers for the Multi-Agent Platform."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import backend.config as config


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Database:
    """Thread-safe SQLite wrapper managing relational persistence."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or config.DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create all relational tables and indexes if they do not exist."""
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_sessions (
                    token TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS platform_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_configs (
                    agent_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    icon TEXT NOT NULL,
                    category TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    provider TEXT NOT NULL DEFAULT 'groq',
                    model TEXT NOT NULL,
                    temperature REAL NOT NULL DEFAULT 0.4,
                    max_tokens INTEGER NOT NULL DEFAULT 1200,
                    system_prompt TEXT NOT NULL,
                    capabilities_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    agent_id TEXT,
                    execution_id TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS uploaded_files (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    original_name TEXT NOT NULL,
                    stored_name TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    file_category TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS executions (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    conversation_id TEXT,
                    mode TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    selected_agents_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    final_output TEXT NOT NULL DEFAULT '',
                    total_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    total_completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    duration_ms INTEGER NOT NULL DEFAULT 0,
                    logs_json TEXT NOT NULL DEFAULT '[]',
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    completed_at TEXT,
                    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS agent_responses (
                    id TEXT PRIMARY KEY,
                    execution_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    agent_name TEXT NOT NULL,
                    step_order INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    output_text TEXT NOT NULL DEFAULT '',
                    structured_json TEXT NOT NULL DEFAULT '{}',
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    duration_ms INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT,
                    started_at TEXT,
                    completed_at TEXT,
                    FOREIGN KEY (execution_id) REFERENCES executions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_executions_user ON executions(user_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_agent_resp_exec ON agent_responses(execution_id, step_order);
                """
            )
            # Migrate retired Groq vision model IDs if present from earlier runs
            retired = ("meta-llama/llama-4-scout-17b-16e-instruct", "meta-llama/llama-4-maverick-17b-128e-instruct")
            default_vision = config.DEFAULT_VISION_MODELS["groq"][0]
            conn.execute(
                "UPDATE agent_configs SET model = ? WHERE agent_id = 'image' AND model IN (?, ?)",
                (default_vision, retired[0], retired[1]),
            )
            conn.execute(
                "UPDATE platform_settings SET value = ? WHERE key = 'vision_model' AND value IN (?, ?)",
                (default_vision, retired[0], retired[1]),
            )

    # --- Users & Sessions ---
    def create_user(self, user_id: str, username: str, email: str, password_hash: str, role: str = "user") -> Dict[str, Any]:
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO users (id, username, email, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, username, email.lower(), password_hash, role, now),
            )
        return {"id": user_id, "username": username, "email": email.lower(), "role": role, "created_at": now}

    def get_user_by_username_or_email(self, identifier: str) -> Optional[Dict[str, Any]]:
        key = identifier.strip().lower()
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE lower(username) = ? OR lower(email) = ?",
                (key, key),
            ).fetchone()
        return dict(row) if row else None

    def get_user_by_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT id, username, email, role, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        return dict(row) if row else None

    def create_session(self, token: str, user_id: str, expires_at: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO user_sessions (token, user_id, expires_at, created_at) VALUES (?, ?, ?, ?)",
                (token, user_id, expires_at, utc_now()),
            )

    def get_session_user(self, token: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.username, u.email, u.role, s.expires_at
                FROM user_sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ?
                """,
                (token,),
            ).fetchone()
        return dict(row) if row else None

    def delete_session(self, token: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM user_sessions WHERE token = ?", (token,))

    # --- Platform Settings ---
    def set_setting(self, key: str, value: str) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO platform_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, utc_now()),
            )

    def get_all_settings(self) -> Dict[str, str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT key, value FROM platform_settings").fetchall()
        return {row["key"]: row["value"] for row in rows}

    # --- Agent Configurations ---
    def upsert_agent_config(self, cfg: Dict[str, Any], overwrite: bool = False) -> None:
        now = utc_now()
        caps_json = json.dumps(cfg.get("capabilities", []))
        with self.connect() as conn:
            if overwrite:
                conn.execute(
                    """
                    INSERT INTO agent_configs
                        (agent_id, name, description, icon, category, enabled, provider, model, temperature, max_tokens, system_prompt, capabilities_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(agent_id) DO UPDATE SET
                        enabled = excluded.enabled,
                        provider = excluded.provider,
                        model = excluded.model,
                        temperature = excluded.temperature,
                        max_tokens = excluded.max_tokens,
                        system_prompt = excluded.system_prompt,
                        updated_at = excluded.updated_at
                    """,
                    (
                        cfg["agent_id"], cfg["name"], cfg["description"], cfg["icon"], cfg["category"],
                        1 if cfg.get("enabled", True) else 0, cfg["provider"], cfg["model"],
                        float(cfg["temperature"]), int(cfg["max_tokens"]), cfg["system_prompt"], caps_json, now,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO agent_configs
                        (agent_id, name, description, icon, category, enabled, provider, model, temperature, max_tokens, system_prompt, capabilities_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cfg["agent_id"], cfg["name"], cfg["description"], cfg["icon"], cfg["category"],
                        1 if cfg.get("enabled", True) else 0, cfg["provider"], cfg["model"],
                        float(cfg["temperature"]), int(cfg["max_tokens"]), cfg["system_prompt"], caps_json, now,
                    ),
                )

    def list_agent_configs(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM agent_configs ORDER BY rowid").fetchall()
        result: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["enabled"] = bool(item["enabled"])
            item["capabilities"] = json.loads(item.pop("capabilities_json", "[]"))
            result.append(item)
        return result

    def get_agent_config(self, agent_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM agent_configs WHERE agent_id = ?", (agent_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["enabled"] = bool(item["enabled"])
        item["capabilities"] = json.loads(item.pop("capabilities_json", "[]"))
        return item

    def update_agent_config(self, agent_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        allowed = {"enabled", "provider", "model", "temperature", "max_tokens", "system_prompt"}
        filtered = {k: v for k, v in updates.items() if k in allowed and v is not None}
        if not filtered:
            return self.get_agent_config(agent_id)
        if "enabled" in filtered:
            filtered["enabled"] = 1 if filtered["enabled"] else 0
        filtered["updated_at"] = utc_now()
        set_clause = ", ".join(f"{col} = ?" for col in filtered)
        values = list(filtered.values()) + [agent_id]
        with self.connect() as conn:
            conn.execute(f"UPDATE agent_configs SET {set_clause} WHERE agent_id = ?", values)
        return self.get_agent_config(agent_id)

    # --- Conversations & Messages ---
    def create_conversation(self, conv_id: str, user_id: str, title: str) -> Dict[str, Any]:
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO conversations (id, user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (conv_id, user_id, title, now, now),
            )
        return {"id": conv_id, "user_id": user_id, "title": title, "created_at": now, "updated_at": now}

    def list_conversations(self, user_id: str) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*, COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.user_id = ?
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                """,
                (user_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_conversation(self, conv_id: str, user_id: str) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            conv = conn.execute(
                "SELECT * FROM conversations WHERE id = ? AND user_id = ?",
                (conv_id, user_id),
            ).fetchone()
            if not conv:
                return None
            msgs = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC, rowid ASC",
                (conv_id,),
            ).fetchall()
        data = dict(conv)
        parsed_msgs = []
        for m in msgs:
            item = dict(m)
            item["metadata"] = json.loads(item.pop("metadata_json", "{}"))
            parsed_msgs.append(item)
        data["messages"] = parsed_msgs
        return data

    def delete_conversation(self, conv_id: str, user_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ? AND user_id = ?", (conv_id, user_id))
            return cur.rowcount > 0

    def add_message(
        self,
        msg_id: str,
        conversation_id: str,
        role: str,
        content: str,
        agent_id: Optional[str] = None,
        execution_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now = utc_now()
        meta_json = json.dumps(metadata or {})
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (id, conversation_id, role, content, agent_id, execution_id, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (msg_id, conversation_id, role, content, agent_id, execution_id, meta_json, now),
            )
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
        return {
            "id": msg_id,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "agent_id": agent_id,
            "execution_id": execution_id,
            "metadata": metadata or {},
            "created_at": now,
        }

    # --- Uploaded Files ---
    def save_uploaded_file(self, record: Dict[str, Any]) -> Dict[str, Any]:
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO uploaded_files
                    (id, user_id, original_name, stored_name, file_path, mime_type, file_category, size_bytes, sha256, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["id"], record["user_id"], record["original_name"], record["stored_name"],
                    record["file_path"], record["mime_type"], record["file_category"],
                    record["size_bytes"], record["sha256"], json.dumps(record.get("metadata", {})), now,
                ),
            )
        record["created_at"] = now
        return record

    def get_uploaded_file(self, file_id: str, user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            if user_id:
                row = conn.execute(
                    "SELECT * FROM uploaded_files WHERE id = ? AND user_id = ?",
                    (file_id, user_id),
                ).fetchone()
            else:
                row = conn.execute("SELECT * FROM uploaded_files WHERE id = ?", (file_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["metadata"] = json.loads(item.pop("metadata_json", "{}"))
        return item

    def list_uploaded_files(self, user_id: str, category: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if category:
                rows = conn.execute(
                    "SELECT * FROM uploaded_files WHERE user_id = ? AND file_category = ? ORDER BY created_at DESC",
                    (user_id, category),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM uploaded_files WHERE user_id = ? ORDER BY created_at DESC",
                    (user_id,),
                ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["metadata"] = json.loads(item.pop("metadata_json", "{}"))
            out.append(item)
        return out

    # --- Executions & Agent Responses ---
    def create_execution(
        self,
        execution_id: str,
        user_id: str,
        conversation_id: Optional[str],
        mode: str,
        prompt: str,
        selected_agents: List[str],
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO executions (id, user_id, conversation_id, mode, prompt, selected_agents_json, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'queued', ?)
                """,
                (execution_id, user_id, conversation_id, mode, prompt, json.dumps(selected_agents), utc_now()),
            )

    def update_execution(
        self,
        execution_id: str,
        status: str,
        final_output: str = "",
        total_prompt_tokens: int = 0,
        total_completion_tokens: int = 0,
        total_tokens: int = 0,
        duration_ms: int = 0,
        logs: Optional[List[Dict[str, Any]]] = None,
        error_message: Optional[str] = None,
        completed: bool = False,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE executions SET
                    status = ?,
                    final_output = ?,
                    total_prompt_tokens = ?,
                    total_completion_tokens = ?,
                    total_tokens = ?,
                    duration_ms = ?,
                    logs_json = ?,
                    error_message = ?,
                    completed_at = COALESCE(?, completed_at)
                WHERE id = ?
                """,
                (
                    status,
                    final_output,
                    total_prompt_tokens,
                    total_completion_tokens,
                    total_tokens,
                    duration_ms,
                    json.dumps(logs or []),
                    error_message,
                    utc_now() if completed else None,
                    execution_id,
                ),
            )

    def upsert_agent_response(
        self,
        resp_id: str,
        execution_id: str,
        agent_id: str,
        agent_name: str,
        step_order: int,
        status: str,
        output_text: str = "",
        structured_data: Optional[Dict[str, Any]] = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        duration_ms: int = 0,
        error_message: Optional[str] = None,
        started_at: Optional[str] = None,
        completed_at: Optional[str] = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_responses
                    (id, execution_id, agent_id, agent_name, step_order, status, output_text, structured_json,
                     prompt_tokens, completion_tokens, total_tokens, duration_ms, error_message, started_at, completed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    status = excluded.status,
                    output_text = excluded.output_text,
                    structured_json = excluded.structured_json,
                    prompt_tokens = excluded.prompt_tokens,
                    completion_tokens = excluded.completion_tokens,
                    total_tokens = excluded.total_tokens,
                    duration_ms = excluded.duration_ms,
                    error_message = excluded.error_message,
                    started_at = COALESCE(excluded.started_at, agent_responses.started_at),
                    completed_at = COALESCE(excluded.completed_at, agent_responses.completed_at)
                """,
                (
                    resp_id, execution_id, agent_id, agent_name, step_order, status, output_text,
                    json.dumps(structured_data or {}), prompt_tokens, completion_tokens, total_tokens,
                    duration_ms, error_message, started_at, completed_at,
                ),
            )

    def get_execution(self, execution_id: str, user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            if user_id:
                row = conn.execute(
                    "SELECT * FROM executions WHERE id = ? AND user_id = ?",
                    (execution_id, user_id),
                ).fetchone()
            else:
                row = conn.execute("SELECT * FROM executions WHERE id = ?", (execution_id,)).fetchone()
            if not row:
                return None
            agents = conn.execute(
                "SELECT * FROM agent_responses WHERE execution_id = ? ORDER BY step_order ASC",
                (execution_id,),
            ).fetchall()

        data = dict(row)
        data["selected_agents"] = json.loads(data.pop("selected_agents_json", "[]"))
        data["logs"] = json.loads(data.pop("logs_json", "[]"))
        parsed_agents = []
        for a in agents:
            item = dict(a)
            item["structured"] = json.loads(item.pop("structured_json", "{}"))
            parsed_agents.append(item)
        data["agent_responses"] = parsed_agents
        return data

    def list_executions(self, user_id: str, limit: int = 30) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM executions WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["selected_agents"] = json.loads(item.pop("selected_agents_json", "[]"))
            item["logs"] = json.loads(item.pop("logs_json", "[]"))
            out.append(item)
        return out
