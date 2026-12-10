"""Streamlit Web UI for Project 2: AI Content Creator with Token Optimization."""

from __future__ import annotations

import streamlit as st

from config import fetch_supported_models, load_global_config


@st.cache_data(ttl=300, show_spinner=False)
def get_live_models(api_key: str) -> list[str]:
    return fetch_supported_models(api_key)
from content_generator import (
    CONTENT_FORMATS,
    SAMPLE_VERBOSE_NOTES,
    TONES,
    GenerationResult,
    generate_optimized_content,
)
from token_optimizer import optimize_prompts

st.set_page_config(
    page_title="AI Content Creator | Token Optimization",
    page_icon="✍️",
    layout="wide",
)


def init_state() -> None:
    cfg = load_global_config()
    if "cfg" not in st.session_state:
        st.session_state.cfg = cfg
    if "topic" not in st.session_state:
        st.session_state.topic = "Token Optimization Strategies for Production LLM Apps"
    if "key_points" not in st.session_state:
        st.session_state.key_points = (
            "- Why prompt bloat increases latency and cost\n"
            "- Key-value prompt structuring vs verbose prose\n"
            "- Extractive context pruning and output token caps"
        )
    if "reference_notes" not in st.session_state:
        st.session_state.reference_notes = ""
    if "last_result" not in st.session_state:
        st.session_state.last_result = None


init_state()
cfg = st.session_state.cfg

with st.sidebar:
    st.title("⚡ Token Optimizer Settings")
    if cfg.has_valid_key:
        st.success("Global `.env` HF API Key loaded")
    else:
        st.error("Missing/invalid `HF_API_KEY` in root `.env`")
    st.caption(f"Config path: `{cfg.env_path}`")

    if st.button("Reload Global .env", use_container_width=True):
        get_live_models.clear()
        st.session_state.cfg = load_global_config()
        st.rerun()

    model_options = get_live_models(cfg.api_key)
    default_idx = model_options.index(cfg.default_model) if cfg.default_model in model_options else 0
    chosen_model = st.selectbox(
        "Hugging Face Model (Live Router List)",
        options=model_options,
        index=default_idx,
    )
    custom_model = st.text_input(
        "Custom Model ID (Optional)",
        value="",
        placeholder="e.g. meta-llama/Llama-3.1-8B-Instruct:fastest",
    ).strip()
    selected_model = custom_model or chosen_model

    opt_mode = st.radio(
        "Optimization Mode",
        options=["Off", "Balanced", "Aggressive"],
        index=1,
        help=(
            "Off: Baseline verbose prompt.\n"
            "Balanced: Compact directive + key-value structure + context pruning.\n"
            "Aggressive: Minimal telegraphic prompt + inline compression."
        ),
    )

    max_input_tokens = st.slider(
        "Max Input Token Budget",
        min_value=100,
        max_value=1000,
        value=260,
        step=20,
        help="Context notes exceeding this budget are extractively pruned by relevance.",
    )

    content_format = st.selectbox("Content Format", options=list(CONTENT_FORMATS.keys()))
    default_out = CONTENT_FORMATS[content_format]["default_max_tokens"]
    max_output_tokens = st.slider(
        "Max Output Tokens",
        min_value=100,
        max_value=1200,
        value=default_out,
        step=20,
    )
    temperature = st.slider("Temperature", min_value=0.0, max_value=1.2, value=0.65, step=0.05)

st.title("✍️ AI Content Creator — Token Optimization Studio")
st.caption(CONTENT_FORMATS[content_format]["desc"])

tab_studio, tab_inspector = st.tabs(["📝 Content Studio", "🔬 Token Optimization Lab"])

with tab_studio:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.session_state.topic = st.text_input("Content Topic", value=st.session_state.topic)
    with col2:
        tone = st.selectbox("Tone", options=TONES)

    audience = st.text_input("Target Audience", value="Python & AI Engineering Trainees")
    st.session_state.key_points = st.text_area(
        "Key Points to Include",
        value=st.session_state.key_points,
        height=95,
    )

    notes_header_col, notes_btn_col = st.columns([3, 1])
    notes_header_col.markdown("**Reference Notes / Background Context (Optional)**")
    if notes_btn_col.button("Load Sample Verbose Notes", use_container_width=True):
        st.session_state.reference_notes = SAMPLE_VERBOSE_NOTES
        st.rerun()

    st.session_state.reference_notes = st.text_area(
        "Reference Notes",
        value=st.session_state.reference_notes,
        height=130,
        label_visibility="collapsed",
        placeholder="Paste long articles or notes here to see extractive token pruning in action...",
    )

    # Live pre-flight token analysis before calling API
    preview_report = optimize_prompts(
        topic=st.session_state.topic,
        content_format=content_format,
        tone=tone,
        audience=audience,
        key_points=st.session_state.key_points,
        reference_notes=st.session_state.reference_notes,
        max_input_tokens=max_input_tokens,
        max_output_tokens=max_output_tokens,
        mode=opt_mode,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Baseline Prompt Tokens", preview_report.raw_tokens)
    m2.metric("Optimized Prompt Tokens", preview_report.opt_tokens)
    m3.metric("Tokens Saved", preview_report.tokens_saved)
    m4.metric("Reduction", f"{preview_report.reduction_pct}%")

    if st.button(
        "🚀 Generate Content",
        type="primary",
        use_container_width=True,
        disabled=not cfg.has_valid_key or not st.session_state.topic.strip(),
    ):
        with st.spinner("Generating optimized content via Hugging Face..."):
            try:
                result = generate_optimized_content(
                    api_key=cfg.api_key,
                    model=selected_model,
                    report=preview_report,
                    max_output_tokens=max_output_tokens,
                    temperature=temperature,
                    timeout=cfg.timeout,
                )
                st.session_state.last_result = result
            except Exception as exc:  # noqa: BLE001
                st.error(f"Generation failed: {exc}")

    last_result: GenerationResult | None = st.session_state.last_result
    if last_result:
        st.divider()
        st.subheader("Generated Content")
        st.markdown(last_result.content)

        if last_result.api_total_tokens is not None:
            u1, u2, u3 = st.columns(3)
            u1.metric("API Prompt Tokens", last_result.api_prompt_tokens)
            u2.metric("API Completion Tokens", last_result.api_completion_tokens)
            u3.metric("API Total Tokens", last_result.api_total_tokens)

        st.download_button(
            "⬇️ Download as Markdown",
            data=last_result.content,
            file_name=f"{content_format.lower().replace(' ', '_')}.md",
            mime="text/markdown",
        )

with tab_inspector:
    st.subheader("Applied Optimization Techniques")
    for tech in preview_report.applied_techniques:
        st.markdown(f"- ✅ {tech}")

    left, right = st.columns(2)
    with left:
        st.markdown(f"### Unoptimized Prompt (~{preview_report.raw_tokens} tokens)")
        st.caption("System Prompt")
        st.code(preview_report.raw_system_prompt, language="text")
        st.caption("User Prompt")
        st.code(preview_report.raw_user_prompt, language="text")

    with right:
        st.markdown(f"### Optimized Prompt (~{preview_report.opt_tokens} tokens)")
        st.caption("System Prompt")
        st.code(preview_report.opt_system_prompt, language="text")
        st.caption("User Prompt")
        st.code(preview_report.opt_user_prompt, language="text")
