"""Streamlit Web UI for Project 3: AI Quiz Generator (Prompt Engineering + JSON Output)."""

from __future__ import annotations

import streamlit as st

from config import fetch_supported_models, load_global_config


@st.cache_data(ttl=300, show_spinner=False)
def get_live_models(api_key: str) -> list[str]:
    return fetch_supported_models(api_key)
from prompt_builder import (
    BLOOM_LEVELS,
    DIFFICULTIES,
    QUESTION_TYPES,
    build_quiz_prompts,
)
from quiz_engine import QuizGenerationResult, generate_quiz

st.set_page_config(
    page_title="AI Quiz Generator | Prompt Engineering & JSON",
    page_icon="🧠",
    layout="wide",
)


def init_state() -> None:
    cfg = load_global_config()
    if "cfg" not in st.session_state:
        st.session_state.cfg = cfg
    if "quiz_result" not in st.session_state:
        st.session_state.quiz_result = None
    if "submitted" not in st.session_state:
        st.session_state.submitted = False
    if "user_answers" not in st.session_state:
        st.session_state.user_answers = {}


init_state()
cfg = st.session_state.cfg

with st.sidebar:
    st.title("🧪 Quiz Prompt Engineering")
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

    st.subheader("Quiz Parameters")
    topic = st.text_input("Quiz Topic", value="Python Decorators & Generators")
    num_questions = st.slider("Number of Questions", min_value=2, max_value=10, value=5)
    difficulty = st.selectbox("Difficulty", options=DIFFICULTIES, index=1)
    bloom_level = st.selectbox("Bloom's Taxonomy Level", options=list(BLOOM_LEVELS.keys()), index=1)
    question_type = st.selectbox("Question Type", options=QUESTION_TYPES)

    st.subheader("Prompt Engineering Controls")
    include_few_shot = st.checkbox("Include Few-Shot JSON Example", value=True)
    strict_negative = st.checkbox("Strict Negative Constraints", value=True)
    auto_repair = st.checkbox("Auto-Repair Invalid JSON (Retry)", value=True)
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.05,
        help="Lower temperatures improve strict JSON schema adherence.",
    )

    source_material = st.text_area(
        "Optional Source Notes",
        height=100,
        placeholder="Paste training notes to ground the quiz questions...",
    )

    generate_clicked = st.button(
        "⚡ Generate JSON Quiz",
        type="primary",
        use_container_width=True,
        disabled=not cfg.has_valid_key or not topic.strip(),
    )

engineered_prompts = build_quiz_prompts(
    topic=topic or "Python Fundamentals",
    num_questions=num_questions,
    difficulty=difficulty,
    bloom_level=bloom_level,
    question_type=question_type,
    source_material=source_material,
    include_few_shot=include_few_shot,
    strict_negative_constraints=strict_negative,
)

if generate_clicked:
    with st.spinner("Engineering prompt & validating JSON output from Hugging Face..."):
        try:
            result = generate_quiz(
                api_key=cfg.api_key,
                model=selected_model,
                prompts=engineered_prompts,
                temperature=temperature,
                auto_repair=auto_repair,
                timeout=cfg.timeout,
            )
            st.session_state.quiz_result = result
            st.session_state.submitted = False
            st.session_state.user_answers = {}
        except Exception as exc:  # noqa: BLE001
            st.error(f"Quiz generation failed: {exc}")

st.title("🧠 AI Quiz Generator — Prompt Engineering & JSON Output")

tab_quiz, tab_json, tab_prompt = st.tabs(
    ["📝 Interactive Quiz", "📦 Validated JSON Output", "🔬 Prompt Engineering Lab"]
)

result: QuizGenerationResult | None = st.session_state.quiz_result

with tab_quiz:
    if not result:
        st.info(
            "Configure your topic, Bloom's Taxonomy level, and prompt engineering "
            "options in the sidebar, then click **Generate JSON Quiz**."
        )
    else:
        quiz = result.quiz
        st.subheader(quiz.quiz_title)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Difficulty", quiz.difficulty)
        c2.metric("Bloom Level", quiz.bloom_level)
        c3.metric("Questions", len(quiz.questions))
        c4.metric("JSON Attempts", f"{result.attempts} ({'Repaired' if result.repaired else 'Clean'})")

        st.divider()

        with st.form("quiz_form"):
            for q in quiz.questions:
                st.markdown(f"**Q{q.id}. {q.question}**  \n`{q.concept_tag}` • `{q.type}`")
                choice = st.radio(
                    f"Select answer for Q{q.id}",
                    options=q.options,
                    index=None,
                    key=f"q_radio_{q.id}",
                    label_visibility="collapsed",
                )
                st.session_state.user_answers[q.id] = choice
                st.write("")

            submitted = st.form_submit_button("✅ Submit Quiz", type="primary")
            if submitted:
                st.session_state.submitted = True

        if st.session_state.submitted:
            score = 0
            for q in quiz.questions:
                picked = st.session_state.user_answers.get(q.id)
                if picked == q.correct_answer:
                    score += 1

            pct = round((score / len(quiz.questions)) * 100, 1)
            st.success(f"Final Score: **{score} / {len(quiz.questions)} ({pct}%)**")

            for q in quiz.questions:
                picked = st.session_state.user_answers.get(q.id)
                is_right = picked == q.correct_answer
                badge = "✅ Correct" if is_right else "❌ Incorrect"
                with st.expander(f"Q{q.id}: {badge} — {q.question}", expanded=not is_right):
                    st.write(f"**Your Answer:** {picked or 'No answer selected'}")
                    st.write(f"**Correct Answer:** {q.correct_answer}")
                    st.info(f"**Explanation:** {q.explanation}")

with tab_json:
    if not result:
        st.info("Generate a quiz to inspect and download its Pydantic-validated JSON output.")
    else:
        st.success(
            f"Pydantic schema validation passed in {result.attempts} attempt(s)."
            + (" (Self-repaired via error feedback loop)" if result.repaired else "")
        )
        st.download_button(
            "⬇️ Download Validated Quiz (.json)",
            data=result.validated_json,
            file_name=f"{result.quiz.topic.lower().replace(' ', '_')}_quiz.json",
            mime="application/json",
        )
        st.subheader("Validated JSON Payload")
        st.code(result.validated_json, language="json")

        with st.expander("Raw Model Response"):
            st.code(result.raw_response, language="text")

with tab_prompt:
    st.subheader("Engineered Prompt Anatomy")
    st.markdown(
        "Inspect how **Role Framing**, **Bloom's Taxonomy**, **JSON Schema Contracts**, "
        "**Few-Shot Exemplars**, and **Negative Constraints** are combined."
    )
    st.markdown("**System Prompt**")
    st.code(engineered_prompts.system_prompt, language="text")
    st.markdown("**User Prompt**")
    st.code(engineered_prompts.user_prompt, language="text")
