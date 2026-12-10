"""Groq-powered Personal Assistant engine with native tool calling."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List

from groq import Groq

from workspace_store import (
    add_task,
    complete_task_by_query,
    get_workspace_summary,
    save_note,
)

ASSISTANT_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "Get the current local date, weekday, and time.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_workspace_summary",
            "description": "Read the user's current pending tasks, completed tasks, and saved notes.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_task",
            "description": "Add a new task or reminder to the user's personal task board.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short actionable task title"},
                    "priority": {
                        "type": "string",
                        "enum": ["High", "Medium", "Low"],
                        "description": "Task urgency level",
                    },
                    "due_date": {
                        "type": "string",
                        "description": "Optional due date or timeframe, e.g. 'Today 5 PM' or '2026-12-12'",
                    },
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "complete_task",
            "description": "Mark an existing pending task as completed by ID or keyword.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Task ID or matching keyword from the title"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Save a personal note, meeting summary, or idea for later reference.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short note title"},
                    "content": {"type": "string", "description": "Full note body"},
                    "tag": {"type": "string", "description": "Category tag such as Work, Study, or Idea"},
                },
                "required": ["title", "content"],
            },
        },
    },
]


@dataclass
class AssistantTurnResult:
    """Assistant response plus record of any tools invoked during the turn."""

    reply: str
    tool_actions: List[str] = field(default_factory=list)


def _execute_tool(name: str, args: Dict[str, Any]) -> str:
    if name == "get_current_datetime":
        now = datetime.now()
        return json.dumps(
            {
                "date": now.strftime("%Y-%m-%d"),
                "weekday": now.strftime("%A"),
                "time": now.strftime("%H:%M:%S"),
            }
        )
    if name == "get_workspace_summary":
        return json.dumps(get_workspace_summary())
    if name == "add_task":
        created = add_task(
            title=args.get("title", "Untitled Task"),
            priority=args.get("priority", "Medium"),
            due_date=args.get("due_date", ""),
        )
        return json.dumps({"status": "created", "task": created})
    if name == "complete_task":
        updated = complete_task_by_query(args.get("query", ""))
        if updated:
            return json.dumps({"status": "completed", "task": updated})
        return json.dumps({"status": "not_found", "message": "No matching pending task found."})
    if name == "save_note":
        created = save_note(
            title=args.get("title", "Quick Note"),
            content=args.get("content", ""),
            tag=args.get("tag", "General"),
        )
        return json.dumps({"status": "saved", "note": created})
    return json.dumps({"error": f"Unknown tool: {name}"})


def run_assistant_turn(
    api_key: str,
    model: str,
    user_name: str,
    assistant_style: str,
    chat_history: List[Dict[str, str]],
    enable_tools: bool = True,
    temperature: float = 0.5,
    timeout: int = 60,
) -> AssistantTurnResult:
    """Execute one conversational turn with optional Groq tool calling."""
    client = Groq(api_key=api_key, timeout=timeout)

    system_prompt = (
        f"You are {user_name}'s proactive, organized AI Personal Assistant. "
        f"Communication style: {assistant_style}. "
        "When the user asks to add/complete tasks, save notes, check their schedule/tasks, "
        "or asks what date/time it is, call the appropriate tool instead of guessing. "
        "Keep responses actionable, clear, and well-structured."
    )

    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}] + [
        {"role": m["role"], "content": m["content"]}
        for m in chat_history[-14:]
        if m.get("role") in ("user", "assistant")
    ]

    tool_actions: List[str] = []

    for _round in range(4):
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 1024,
        }
        if enable_tools:
            kwargs["tools"] = ASSISTANT_TOOLS
            kwargs["tool_choice"] = "auto"

        response = client.chat.completions.create(**kwargs)
        msg = response.choices[0].message

        if not getattr(msg, "tool_calls", None):
            return AssistantTurnResult(
                reply=(msg.content or "").strip(),
                tool_actions=tool_actions,
            )

        # Append assistant message with tool calls, then execute each tool
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        for tc in msg.tool_calls:
            fn_name = tc.function.name
            try:
                fn_args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                fn_args = {}

            result_json = _execute_tool(fn_name, fn_args)
            tool_actions.append(f"{fn_name}({json.dumps(fn_args)})")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_json,
                }
            )

    # Final fallback synthesis if max tool rounds reached
    final_resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=1024,
    )
    return AssistantTurnResult(
        reply=(final_resp.choices[0].message.content or "").strip(),
        tool_actions=tool_actions,
    )
