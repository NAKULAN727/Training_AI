"""Persistent JSON workspace store for tasks, notes, and reminders."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

DATA_PATH = Path(__file__).resolve().parent / "data" / "assistant_state.json"


def _default_state() -> dict:
    return {
        "tasks": [],
        "notes": [],
        "next_task_id": 1,
        "next_note_id": 1,
    }


def load_workspace() -> dict:
    """Load persisted tasks and notes from disk."""
    if not DATA_PATH.exists():
        return _default_state()
    try:
        data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
        base = _default_state()
        base.update(data)
        return base
    except json.JSONDecodeError:
        return _default_state()


def save_workspace(state: dict) -> None:
    """Persist workspace state to disk."""
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def add_task(title: str, priority: str = "Medium", due_date: str = "") -> Dict:
    """Create and persist a new task."""
    state = load_workspace()
    task_id = state["next_task_id"]
    norm_priority = priority.capitalize() if priority.lower() in ("high", "medium", "low") else "Medium"
    task = {
        "id": task_id,
        "title": title.strip(),
        "priority": norm_priority,
        "due_date": due_date.strip() or "Unscheduled",
        "done": False,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    state["tasks"].append(task)
    state["next_task_id"] = task_id + 1
    save_workspace(state)
    return task


def toggle_task_status(task_id: int, done: bool = True) -> Dict | None:
    """Mark a task as done or pending by ID."""
    state = load_workspace()
    for task in state["tasks"]:
        if task["id"] == task_id:
            task["done"] = done
            save_workspace(state)
            return task
    return None


def complete_task_by_query(query: str) -> Dict | None:
    """Find the first pending task matching a keyword/ID and mark it done."""
    state = load_workspace()
    q = query.strip().lower()
    for task in state["tasks"]:
        if not task["done"] and (str(task["id"]) == q or q in task["title"].lower()):
            task["done"] = True
            save_workspace(state)
            return task
    return None


def delete_task(task_id: int) -> bool:
    """Remove a task by ID."""
    state = load_workspace()
    before = len(state["tasks"])
    state["tasks"] = [t for t in state["tasks"] if t["id"] != task_id]
    if len(state["tasks"]) != before:
        save_workspace(state)
        return True
    return False


def save_note(title: str, content: str, tag: str = "General") -> Dict:
    """Create and persist a personal note."""
    state = load_workspace()
    note_id = state["next_note_id"]
    note = {
        "id": note_id,
        "title": title.strip(),
        "content": content.strip(),
        "tag": tag.strip() or "General",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    state["notes"].append(note)
    state["next_note_id"] = note_id + 1
    save_workspace(state)
    return note


def delete_note(note_id: int) -> bool:
    """Delete a note by ID."""
    state = load_workspace()
    before = len(state["notes"])
    state["notes"] = [n for n in state["notes"] if n["id"] != note_id]
    if len(state["notes"]) != before:
        save_workspace(state)
        return True
    return False


def get_workspace_summary() -> Dict[str, List[Dict]]:
    """Return all open/completed tasks and saved notes."""
    state = load_workspace()
    return {
        "pending_tasks": [t for t in state["tasks"] if not t["done"]],
        "completed_tasks": [t for t in state["tasks"] if t["done"]],
        "notes": state["notes"],
    }
