"""Streamlit Web UI for Project 1: AI Chatbot with API Auth & Conversation History."""

from __future__ import annotations

import json
import streamlit as st

from auth import AuthResult, verify_hf_api_key
from chat_engine import (
    PERSONAS,
    build_api_messages,
    delete_conversation,
    export_markdown,
    list_saved_conversations,
    load_conversation,
    save_conversation,
    stream_chat_reply,
    utc_timestamp,
)
from config import fetch_supported_models, load_global_config


@st.cache_data(ttl=300, show_spinner=False)
def get_live_models(api_key: str) -> list[str]:
    return fetch_supported_models(api_key)

st.set_page_config(
    page_title="AI Chatbot | HF Auth & History",
    page_icon="🤖",
    layout="wide",
)

CUSTOM_CSS = """
<style>
.auth-card {
    padding: 0.85rem 1rem;
    border-radius: 0.6rem;
    border: 1px solid rgba(128, 128, 128, 0.25);
    margin-bottom: 0.75rem;
}
.auth-ok {
    border-left: 4px solid #16a34a;
    background: rgba(22, 163, 74, 0.08);
}
.auth-err {
    border-left: 4px solid #dc2626;
    background: rgba(220, 38, 38, 0.08);
}
.meta-caption {
    font-size: 0.8rem;
    color: #6b7280;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def init_state() -> None:
    """Initialize Streamlit session state variables."""
    cfg = load_global_config()
    if "global_cfg" not in st.session_state:
        st.session_state.global_cfg = cfg
    if "api_key" not in st.session_state:
        st.session_state.api_key = cfg.api_key
    if "auth_result" not in st.session_state:
        st.session_state.auth_result = verify_hf_api_key(st.session_state.api_key)
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_name" not in st.session_state:
        st.session_state.session_name = "Training Session 1"
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = cfg.default_model
    if "persona" not in st.session_state:
        st.session_state.persona = "Technical Mentor"
    if "system_prompt" not in st.session_state:
        st.session_state.system_prompt = PERSONAS["Technical Mentor"]


init_state()


def render_auth_card(result: AuthResult) -> None:
    """Render live Hugging Face API authentication status in the sidebar."""
    css_class = "auth-ok" if result.is_valid else "auth-err"
    icon = "🟢" if result.is_valid else "🔴"
    details = ""
    if result.is_valid:
        details = (
            f"<br><small>User: <b>@{result.username}</b> ({result.account_type})<br>"
            f"Role: <code>{result.token_role}</code> | Key: <code>{result.masked_key}</code></small>"
        )
    elif result.masked_key:
        details = f"<br><small>Key: <code>{result.masked_key}</code></small>"

    st.markdown(
        f'<div class="auth-card {css_class}">'
        f"<strong>{icon} {result.status_label}</strong><br>"
        f"<small>{result.message}</small>{details}"
        f"</div>",
        unsafe_allow_html=True,
    )


with st.sidebar:
    st.title("⚙️ Chatbot Control Panel")
    st.caption(f"Global `.env`: `{st.session_state.global_cfg.env_path}`")

    # --- 1. API Authentication Section ---
    st.subheader("1. Hugging Face Authentication")
    render_auth_card(st.session_state.auth_result)

    with st.expander("Override / Re-authenticate API Key", expanded=not st.session_state.auth_result.is_valid):
        manual_key = st.text_input(
            "Session HF API Key",
            value=st.session_state.api_key,
            type="password",
            help="Defaults to HF_API_KEY from the global .env file.",
        )
        col_a, col_b = st.columns(2)
        if col_a.button("Verify Key", use_container_width=True):
            get_live_models.clear()
            st.session_state.api_key = manual_key.strip()
            st.session_state.auth_result = verify_hf_api_key(st.session_state.api_key)
            st.rerun()
        if col_b.button("Reload .env", use_container_width=True):
            get_live_models.clear()
            fresh_cfg = load_global_config()
            st.session_state.global_cfg = fresh_cfg
            st.session_state.api_key = fresh_cfg.api_key
            st.session_state.auth_result = verify_hf_api_key(fresh_cfg.api_key)
            st.session_state.selected_model = fresh_cfg.default_model
            st.rerun()

    # --- 2. Model & Context Settings ---
    st.subheader("2. Model & Context Window")
    model_options = get_live_models(st.session_state.api_key)
    if st.session_state.selected_model not in model_options:
        st.session_state.selected_model = model_options[0]
    chosen_model = st.selectbox(
        "Hugging Face Model (Live Router List)",
        options=model_options,
        index=model_options.index(st.session_state.selected_model),
    )
    custom_model = st.text_input(
        "Custom Model ID (Optional)",
        value="",
        placeholder="e.g. meta-llama/Llama-3.1-8B-Instruct:fastest",
    ).strip()
    st.session_state.selected_model = custom_model or chosen_model

    persona_choices = list(PERSONAS.keys()) + ["Custom"]
    chosen_persona = st.selectbox(
        "System Persona",
        options=persona_choices,
        index=persona_choices.index(st.session_state.persona)
        if st.session_state.persona in persona_choices
        else 0,
    )
    if chosen_persona != st.session_state.persona:
        st.session_state.persona = chosen_persona
        if chosen_persona in PERSONAS:
            st.session_state.system_prompt = PERSONAS[chosen_persona]

    st.session_state.system_prompt = st.text_area(
        "System Prompt",
        value=st.session_state.system_prompt,
        height=90,
    )

    temperature = st.slider("Temperature", min_value=0.0, max_value=1.5, value=0.7, step=0.05)
    max_tokens = st.slider("Max Reply Tokens", min_value=128, max_value=2048, value=512, step=64)
    window_turns = st.slider(
        "Context Memory (Turns)",
        min_value=1,
        max_value=20,
        value=8,
        help="Number of recent user+assistant turns sent to the model API.",
    )

    # --- 3. Conversation History Persistence ---
    st.subheader("3. Conversation History")
    st.session_state.session_name = st.text_input(
        "Session Title",
        value=st.session_state.session_name,
    )

    c1, c2 = st.columns(2)
    if c1.button("💾 Save", use_container_width=True, disabled=not st.session_state.messages):
        saved_path = save_conversation(
            session_name=st.session_state.session_name,
            model=st.session_state.selected_model,
            persona=st.session_state.persona,
            system_prompt=st.session_state.system_prompt,
            messages=st.session_state.messages,
        )
        st.success(f"Saved: {saved_path.name}")

    if c2.button("🗑️ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    saved_files = list_saved_conversations()
    if saved_files:
        selected_file = st.selectbox(
            "Saved Sessions",
            options=saved_files,
            format_func=lambda p: p.stem,
        )
        l1, l2 = st.columns(2)
        if l1.button("📂 Load", use_container_width=True):
            data = load_conversation(selected_file)
            if data:
                st.session_state.session_name = data.get("session_name", selected_file.stem)
                st.session_state.messages = data.get("messages", [])
                st.session_state.persona = data.get("persona", "Custom")
                st.session_state.system_prompt = data.get(
                    "system_prompt", st.session_state.system_prompt
                )
                st.rerun()
        if l2.button("❌ Delete", use_container_width=True):
            delete_conversation(selected_file)
            st.rerun()

    if st.session_state.messages:
        st.download_button(
            "⬇️ Export JSON",
            data=json.dumps(st.session_state.messages, indent=2),
            file_name=f"{st.session_state.session_name.replace(' ', '_')}.json",
            mime="application/json",
            use_container_width=True,
        )
        st.download_button(
            "⬇️ Export Markdown",
            data=export_markdown(
                st.session_state.session_name,
                st.session_state.selected_model,
                st.session_state.messages,
            ),
            file_name=f"{st.session_state.session_name.replace(' ', '_')}.md",
            mime="text/markdown",
            use_container_width=True,
        )

# --- Main Chat Workspace ---
st.title("🤖 AI Chatbot — Hugging Face API & Conversation History")
m1, m2, m3 = st.columns(3)
m1.metric("Auth Status", st.session_state.auth_result.status_label)
m2.metric("Active Model", st.session_state.selected_model.split("/")[-1])
m3.metric("Messages in History", len(st.session_state.messages))

if not st.session_state.auth_result.is_valid:
    st.warning(
        "Authenticate with a valid Hugging Face API key in the global `.env` file "
        "(or via the sidebar) before sending messages."
    )

if not st.session_state.messages:
    st.info("Start a conversation below, or click a quick starter prompt:")
    starters = [
        "Explain how API token authentication works in REST & Hugging Face.",
        "What is a sliding context window in LLM chatbots?",
        "Write a Python function to safely load secrets from a .env file.",
    ]
    cols = st.columns(len(starters))
    for idx, starter in enumerate(starters):
        if cols[idx].button(starter, use_container_width=True):
            st.session_state.pending_prompt = starter
            st.rerun()

# Render existing transcript
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("timestamp"):
            st.caption(msg["timestamp"])

# Accept input from chat box or starter button
user_input = st.chat_input(
    "Ask anything...",
    disabled=not st.session_state.auth_result.is_valid,
)
if not user_input and "pending_prompt" in st.session_state:
    if st.session_state.auth_result.is_valid:
        user_input = st.session_state.pop("pending_prompt")
    else:
        st.session_state.pop("pending_prompt")

if user_input:
    user_entry = {
        "role": "user",
        "content": user_input,
        "timestamp": utc_timestamp(),
    }
    st.session_state.messages.append(user_entry)
    with st.chat_message("user"):
        st.markdown(user_input)
        st.caption(user_entry["timestamp"])

    api_messages = build_api_messages(
        history=st.session_state.messages,
        system_prompt=st.session_state.system_prompt,
        window_turns=window_turns,
    )

    with st.chat_message("assistant"):
        try:
            reply_text = st.write_stream(
                stream_chat_reply(
                    api_key=st.session_state.api_key,
                    model=st.session_state.selected_model,
                    messages=api_messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=st.session_state.global_cfg.timeout,
                )
            )
            assistant_ts = utc_timestamp()
            st.caption(f"{assistant_ts} • Context sent: {len(api_messages)} messages")
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": reply_text,
                    "timestamp": assistant_ts,
                }
            )
        except Exception as exc:  # noqa: BLE001 - display clear runtime error in UI
            st.error(f"Inference request failed: {exc}")
            if "model_not_supported" in str(exc) or "provider" in str(exc).lower():
                st.info(
                    "Tip: Select another model from the live dropdown in the sidebar, "
                    "or enable Inference Providers in your Hugging Face account settings "
                    "(https://huggingface.co/settings/inference-providers)."
                )
