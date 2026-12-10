"""Streamlit Web UI for Project 4: AI Resume Analyzer & Career Coach (Groq API)."""

from __future__ import annotations

import streamlit as st

from analyzer import ResumeAnalysis, analyze_resume_with_groq, stream_resume_coach_reply
from config import fetch_groq_chat_models, load_global_config
from resume_parser import SAMPLE_JD, SAMPLE_RESUME, extract_resume_text

st.set_page_config(
    page_title="AI Resume Analyzer | Groq",
    page_icon="📄",
    layout="wide",
)


@st.cache_data(ttl=300, show_spinner=False)
def get_live_models(api_key: str) -> list[str]:
    return fetch_groq_chat_models(api_key)


def init_state() -> None:
    cfg = load_global_config()
    if "cfg" not in st.session_state:
        st.session_state.cfg = cfg
    if "resume_text" not in st.session_state:
        st.session_state.resume_text = ""
    if "jd_text" not in st.session_state:
        st.session_state.jd_text = ""
    if "analysis" not in st.session_state:
        st.session_state.analysis = None
    if "coach_messages" not in st.session_state:
        st.session_state.coach_messages = []


init_state()
cfg = st.session_state.cfg

with st.sidebar:
    st.title("📄 Resume Analyzer (Groq)")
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

    target_level = st.selectbox(
        "Target Seniority",
        options=["Entry / Intern", "Mid-Level (1-4 yrs)", "Senior / Lead"],
        index=1,
    )

    st.divider()
    if st.button("Load Sample Resume & JD", use_container_width=True):
        st.session_state.resume_text = SAMPLE_RESUME
        st.session_state.jd_text = SAMPLE_JD
        st.session_state.analysis = None
        st.rerun()

    if st.button("Clear Chat & Analysis", use_container_width=True):
        st.session_state.analysis = None
        st.session_state.coach_messages = []
        st.rerun()

st.title("📄 AI Resume Analyzer & Career Coach — Groq LPU")

tab_input, tab_report, tab_chat = st.tabs(
    ["1️⃣ Resume & Job Input", "2️⃣ ATS Audit Report", "3️⃣ Resume Coach Chatbot"]
)

with tab_input:
    uploaded = st.file_uploader(
        "Upload Resume (PDF, TXT, or Markdown)",
        type=["pdf", "txt", "md"],
    )
    if uploaded is not None:
        try:
            extracted, note = extract_resume_text(uploaded)
            st.session_state.resume_text = extracted
            st.success(note)
        except Exception as exc:  # noqa: BLE001
            st.error(str(exc))

    col_left, col_right = st.columns(2)
    with col_left:
        st.session_state.resume_text = st.text_area(
            "Resume Content",
            value=st.session_state.resume_text,
            height=320,
            placeholder="Paste resume text here or upload a file above...",
        )
    with col_right:
        st.session_state.jd_text = st.text_area(
            "Target Job Description (Optional)",
            value=st.session_state.jd_text,
            height=320,
            placeholder="Paste the job description to get ATS keyword matching & gap analysis...",
        )

    if st.button(
        "🔍 Analyze Resume with Groq",
        type="primary",
        use_container_width=True,
        disabled=not cfg.has_valid_key or not st.session_state.resume_text.strip(),
    ):
        with st.spinner("Running structured ATS audit on Groq..."):
            try:
                st.session_state.analysis = analyze_resume_with_groq(
                    api_key=cfg.api_key,
                    model=selected_model,
                    resume_text=st.session_state.resume_text,
                    job_description=st.session_state.jd_text,
                    target_level=target_level,
                    timeout=cfg.timeout,
                )
                st.success("Analysis complete! Open the **2️⃣ ATS Audit Report** tab or ask questions in **3️⃣ Resume Coach Chatbot**.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Analysis failed: {exc}")

with tab_report:
    analysis: ResumeAnalysis | None = st.session_state.analysis
    if not analysis:
        st.info("Upload or paste a resume in **1️⃣ Resume & Job Input** and click **Analyze Resume with Groq**.")
    else:
        st.subheader(analysis.candidate_headline)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Overall Score", f"{analysis.overall_score}/100")
        m2.metric("ATS JD Match", f"{analysis.ats_match_score}/100")
        m3.metric("Matched Skills", len(analysis.matched_skills))
        m4.metric("Missing Skills", len(analysis.missing_skills))

        st.progress(analysis.ats_match_score / 100)
        st.info(analysis.executive_summary)

        s1, s2 = st.columns(2)
        with s1:
            st.markdown("### ✅ Matched Skills")
            st.write(", ".join(f"`{s}`" for s in analysis.matched_skills) or "_None detected_")
            st.markdown("### 💪 Key Strengths")
            for item in analysis.strengths:
                st.markdown(f"- {item}")

        with s2:
            st.markdown("### ⚠️ Missing / Weakly Evidenced Skills")
            st.write(", ".join(f"`{s}`" for s in analysis.missing_skills) or "_No major gaps_")
            st.markdown("### 🔧 Improvement Gaps")
            for item in analysis.improvement_gaps:
                st.markdown(f"- {item}")

        st.divider()
        st.markdown("### ✍️ Actionable Bullet Rewrites")
        for idx, rw in enumerate(analysis.bullet_rewrites, start=1):
            with st.expander(f"Rewrite #{idx}: {rw.original[:70]}...", expanded=True):
                st.markdown(f"**Before:** {rw.original}")
                st.markdown(f"**After:** {rw.improved}")
                st.caption(f"Why: {rw.reason}")

        st.markdown("### 🎯 Likely Interview Questions")
        for q in analysis.interview_prep_questions:
            st.markdown(f"- {q}")

        st.download_button(
            "⬇️ Download Audit Report (.json)",
            data=analysis.model_dump_json(indent=2),
            file_name="resume_audit_report.json",
            mime="application/json",
        )

with tab_chat:
    if not st.session_state.resume_text.strip():
        st.info("Add a resume in Tab 1 first so the Career Coach has your background context.")
    else:
        if not st.session_state.coach_messages:
            st.caption("Quick prompts:")
            quick = [
                "Rewrite my professional summary for this target job description.",
                "Draft a concise cold email / cover note to the hiring manager.",
                "How should I answer the top interview question for my skill gaps?",
            ]
            qcols = st.columns(len(quick))
            for idx, qtext in enumerate(quick):
                if qcols[idx].button(qtext, use_container_width=True):
                    st.session_state.pending_coach = qtext
                    st.rerun()

        for msg in st.session_state.coach_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        prompt_text = st.chat_input(
            "Ask your Resume Coach anything...",
            disabled=not cfg.has_valid_key,
        )
        if not prompt_text and "pending_coach" in st.session_state:
            prompt_text = st.session_state.pop("pending_coach") if cfg.has_valid_key else None

        if prompt_text:
            st.session_state.coach_messages.append({"role": "user", "content": prompt_text})
            with st.chat_message("user"):
                st.markdown(prompt_text)

            with st.chat_message("assistant"):
                try:
                    reply = st.write_stream(
                        stream_resume_coach_reply(
                            api_key=cfg.api_key,
                            model=selected_model,
                            resume_text=st.session_state.resume_text,
                            job_description=st.session_state.jd_text,
                            analysis=st.session_state.analysis,
                            chat_history=st.session_state.coach_messages,
                            timeout=cfg.timeout,
                        )
                    )
                    st.session_state.coach_messages.append({"role": "assistant", "content": reply})
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Groq request failed: {exc}")
