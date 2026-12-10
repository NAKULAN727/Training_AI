"""Streamlit Web UI for Project 5: AI Personal Assistant (Groq API + Tool Calling)."""

from __future__ import annotations

import streamlit as st

from assistant_engine import run_assistant_turn
from config import fetch_groq_chat_models, load_global_config
from workspace_store import (
    add_task,
    delete_note,
    delete_task,
    load_workspace,
    save_note,
    toggle_task_status,
)

st.set_page_config(
    page_title="AI Personal Assistant | Groq",
    page_icon="🗓️",
    layout="wide",
)


@st.cache_data(ttl=300, show_spinner=False)
def get_live_models(api_key: str) -> list[str]:
    return fetch_groq_chat_models(api_key)


def init_state() -> None:
    cfg = load_global_config()
    if "cfg" not in st.session_state:
        st.session_state.cfg = cfg
    if "pa_messages" not in st.session_state:
        st.session_state.pa_messages = []


init_state()
cfg = st.session_state.cfg

with st.sidebar:
    st.title("🗓️ Personal Assistant (Groq)")
    if cfg.has_valid_key:
        st.success("Global `.env` Groq API Key loaded")
    else:
        st.error("Missing/invalid `GROQ_API_KEY` in root `.env`")
    st.caption(f"Config path: `{cfg.env_path}`")

    if st.button("Reload Global .env", use_container_width=True):
        get_live_models.clear()
        st.session_state.cfg = load_global_config()
        st.rerun()

    model_options = get_live_models(cfg.api_key)
    default_idx = model_options.index(cfg.default_model) if cfg.default_model in model_options else 0
    selected_model = st.selectbox("Groq Model", options=model_options, index=default_idx)

    user_name = st.text_input("Your Name", value="Nakul")
    assistant_style = st.selectbox(
        "Assistant Style",
        options=["Crisp & Executive", "Warm & Encouraging", "Structured Time-Blocker"],
    )
    enable_tools = st.checkbox(
        "Enable Live Task & Note Tool Calling",
        value=True,
        help="Lets the assistant automatically create/complete tasks and save notes from chat.",
    )

    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.pa_messages = []
        st.rerun()

st.title("🗓️ AI Personal Assistant — Tasks, Notes & Daily Planning")

chat_col, board_col = st.columns([3, 2])

with chat_col:
    st.subheader("Assistant Chat")
    if not st.session_state.pa_messages:
        st.info("Try natural commands—the assistant can manage your Task & Note Board directly:")
        starters = [
            "Give me a daily briefing based on my current tasks and notes.",
            "Add a High priority task: Review Groq API projects due Today 6 PM.",
            "Save a note titled 'Training Goals' about mastering prompt engineering and tool calling.",
        ]
        for s in starters:
            if st.button(s, use_container_width=True):
                st.session_state.pending_pa = s
                st.rerun()

    for msg in st.session_state.pa_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("actions"):
                with st.expander("🛠️ Actions Executed", expanded=False):
                    for act in msg["actions"]:
                        st.code(act, language="text")

    user_msg = st.chat_input(
        "Ask to plan your day, add tasks, take notes, or draft emails...",
        disabled=not cfg.has_valid_key,
    )
    if not user_msg and "pending_pa" in st.session_state:
        user_msg = st.session_state.pop("pending_pa") if cfg.has_valid_key else None

    if user_msg:
        st.session_state.pa_messages.append({"role": "user", "content": user_msg})
        with st.chat_message("user"):
            st.markdown(user_msg)

        with st.chat_message("assistant"):
            with st.spinner("Thinking & checking workspace..."):
                try:
                    result = run_assistant_turn(
                        api_key=cfg.api_key,
                        model=selected_model,
                        user_name=user_name.strip() or "User",
                        assistant_style=assistant_style,
                        chat_history=st.session_state.pa_messages,
                        enable_tools=enable_tools,
                        timeout=cfg.timeout,
                    )
                    st.markdown(result.reply)
                    if result.tool_actions:
                        with st.expander("🛠️ Actions Executed", expanded=False):
                            for act in result.tool_actions:
                                st.code(act, language="text")
                    st.session_state.pa_messages.append(
                        {
                            "role": "assistant",
                            "content": result.reply,
                            "actions": result.tool_actions,
                        }
                    )
                    if result.tool_actions:
                        st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Groq request failed: {exc}")

with board_col:
    workspace = load_workspace()
    tasks = workspace["tasks"]
    notes = workspace["notes"]

    st.subheader(f"📋 Tasks ({sum(1 for t in tasks if not t['done'])} pending)")
    with st.expander("➕ Quick Add Task"):
        new_title = st.text_input("Task Title", key="manual_task_title")
        t1, t2 = st.columns(2)
        new_prio = t1.selectbox("Priority", ["High", "Medium", "Low"], index=1)
        new_due = t2.text_input("Due", placeholder="e.g. Tomorrow")
        if st.button("Add Task", use_container_width=True) and new_title.strip():
            add_task(new_title, new_prio, new_due)
            st.rerun()

    if not tasks:
        st.caption("No tasks yet. Ask the assistant to add one!")
    else:
        for t in tasks:
            c_chk, c_txt, c_del = st.columns([0.12, 0.76, 0.12])
            checked = c_chk.checkbox(
                "Done",
                value=t["done"],
                key=f"task_chk_{t['id']}",
                label_visibility="collapsed",
            )
            if checked != t["done"]:
                toggle_task_status(t["id"], checked)
                st.rerun()
            label = f"~~{t['title']}~~" if t["done"] else f"**{t['title']}**"
            c_txt.markdown(f"{label}  \n`#{t['id']}` • `{t['priority']}` • {t['due_date']}")
            if c_del.button("🗑️", key=f"del_task_{t['id']}"):
                delete_task(t["id"])
                st.rerun()

    st.divider()
    st.subheader(f"📝 Notes ({len(notes)})")
    with st.expander("➕ Quick Add Note"):
        n_title = st.text_input("Note Title", key="manual_note_title")
        n_tag = st.text_input("Tag", value="General", key="manual_note_tag")
        n_body = st.text_area("Content", height=80, key="manual_note_body")
        if st.button("Save Note", use_container_width=True) and n_title.strip() and n_body.strip():
            save_note(n_title, n_body, n_tag)
            st.rerun()

    if not notes:
        st.caption("No saved notes yet.")
    else:
        for n in reversed(notes):
            with st.expander(f"[{n['tag']}] {n['title']}"):
                st.write(n["content"])
                st.caption(f"Saved: {n['created_at']}")
                if st.button("Delete Note", key=f"del_note_{n['id']}"):
                    delete_note(n["id"])
                    st.rerun()
