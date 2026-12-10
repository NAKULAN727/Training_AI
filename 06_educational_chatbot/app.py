"""Streamlit Web UI for Project 6: AI Educational Chatbot (Groq API)."""

from __future__ import annotations

import streamlit as st

from config import fetch_groq_chat_models, load_global_config
from tutor_engine import (
    EXPLANATION_STYLES,
    LEARNER_LEVELS,
    TEACHING_MODES,
    build_tutor_system_prompt,
    export_study_notes,
    stream_tutor_reply,
)

st.set_page_config(
    page_title="AI Educational Chatbot | Groq",
    page_icon="🎓",
    layout="wide",
)


@st.cache_data(ttl=300, show_spinner=False)
def get_live_models(api_key: str) -> list[str]:
    return fetch_groq_chat_models(api_key)


def init_state() -> None:
    cfg = load_global_config()
    if "cfg" not in st.session_state:
        st.session_state.cfg = cfg
    if "edu_messages" not in st.session_state:
        st.session_state.edu_messages = []


init_state()
cfg = st.session_state.cfg

with st.sidebar:
    st.title("🎓 AI Tutor Control Panel")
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

    st.subheader("Learning Configuration")
    subject = st.text_input("Subject / Topic", value="Python, Algorithms & AI Engineering")
    level = st.selectbox("Learner Level", options=LEARNER_LEVELS, index=1)
    teaching_mode = st.selectbox("Teaching Mode", options=list(TEACHING_MODES.keys()), index=1)
    style = st.selectbox("Explanation Style", options=EXPLANATION_STYLES, index=0)
    temperature = st.slider("Creativity (Temperature)", 0.0, 1.0, 0.6, 0.05)

    st.divider()
    if st.button("🗑️ New Study Session", use_container_width=True):
        st.session_state.edu_messages = []
        st.rerun()

    if st.session_state.edu_messages:
        st.download_button(
            "⬇️ Download Study Notes (.md)",
            data=export_study_notes(
                subject=subject,
                level=level,
                teaching_mode=teaching_mode,
                messages=st.session_state.edu_messages,
            ),
            file_name="study_notes.md",
            mime="text/markdown",
            use_container_width=True,
        )

system_prompt = build_tutor_system_prompt(
    subject=subject.strip() or "Computer Science",
    level=level,
    teaching_mode=teaching_mode,
    style=style,
)

st.title("🎓 AI Educational Chatbot — Interactive Groq Tutor")
m1, m2, m3 = st.columns(3)
m1.metric("Teaching Mode", teaching_mode)
m2.metric("Level", level.split("/")[0].strip())
m3.metric("Turns in Session", len(st.session_state.edu_messages))

with st.expander("🔍 View Active Pedagogical System Prompt", expanded=False):
    st.code(system_prompt, language="text")

# Quick pedagogical action bar
q_cols = st.columns(4)
quick_actions = [
    ("🪄 Simplify Further", "Explain the last concept even more simply using an everyday analogy."),
    ("💻 Practice Problem", "Give me 1 hands-on practice problem on this topic (wait for my answer)."),
    ("❓ Quick Mini-Quiz", "Test my understanding with 2 quick questions without showing answers yet."),
    ("📝 Session Cheat Sheet", "Summarize everything we've learned so far into bullet-point revision notes."),
]
for idx, (label, prompt_payload) in enumerate(quick_actions):
    if q_cols[idx].button(label, use_container_width=True, disabled=not cfg.has_valid_key):
        st.session_state.pending_edu = prompt_payload
        st.rerun()

if not st.session_state.edu_messages:
    st.info("Ask any question to start learning, or pick a starter topic:")
    starters = [
        "Explain recursion vs iteration with a simple example.",
        "How does backpropagation work in neural networks?",
        "Teach me Python decorators step by step.",
    ]
    scols = st.columns(len(starters))
    for idx, text in enumerate(starters):
        if scols[idx].button(text, use_container_width=True, disabled=not cfg.has_valid_key):
            st.session_state.pending_edu = text
            st.rerun()

for msg in st.session_state.edu_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input(
    "Ask a question, paste code to debug, or submit your answer...",
    disabled=not cfg.has_valid_key,
)
if not user_input and "pending_edu" in st.session_state:
    user_input = st.session_state.pop("pending_edu") if cfg.has_valid_key else None

if user_input:
    st.session_state.edu_messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(
                stream_tutor_reply(
                    api_key=cfg.api_key,
                    model=selected_model,
                    system_prompt=system_prompt,
                    chat_history=st.session_state.edu_messages,
                    temperature=temperature,
                    timeout=cfg.timeout,
                )
            )
            st.session_state.edu_messages.append({"role": "assistant", "content": reply})
        except Exception as exc:  # noqa: BLE001
            st.error(f"Groq request failed: {exc}")
