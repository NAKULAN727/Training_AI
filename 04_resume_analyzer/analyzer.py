"""Groq-powered structured ATS resume analysis and conversational career coach."""

from __future__ import annotations

import json
import re
from typing import Dict, Generator, List

from groq import Groq
from pydantic import BaseModel, Field


class BulletRewrite(BaseModel):
    """Before/after bullet improvement suggestion."""

    original: str
    improved: str
    reason: str


class ResumeAnalysis(BaseModel):
    """Validated JSON schema for structured resume feedback."""

    overall_score: int = Field(..., ge=0, le=100)
    ats_match_score: int = Field(..., ge=0, le=100)
    candidate_headline: str
    executive_summary: str
    matched_skills: List[str] = Field(default_factory=list)
    missing_skills: List[str] = Field(default_factory=list)
    strengths: List[str] = Field(default_factory=list)
    improvement_gaps: List[str] = Field(default_factory=list)
    bullet_rewrites: List[BulletRewrite] = Field(default_factory=list)
    interview_prep_questions: List[str] = Field(default_factory=list)


SCHEMA_GUIDE = {
    "overall_score": "integer 0-100",
    "ats_match_score": "integer 0-100",
    "candidate_headline": "short summary of candidate profile",
    "executive_summary": "2-3 sentence objective assessment",
    "matched_skills": ["skill1", "skill2"],
    "missing_skills": ["missing_skill1", "missing_skill2"],
    "strengths": ["strength1", "strength2"],
    "improvement_gaps": ["gap1", "gap2"],
    "bullet_rewrites": [
        {
            "original": "weak bullet from resume",
            "improved": "quantified action-verb rewrite aligned to JD",
            "reason": "why this rewrite improves impact",
        }
    ],
    "interview_prep_questions": ["question1", "question2", "question3"],
}


def _extract_json(raw: str) -> str:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def analyze_resume_with_groq(
    api_key: str,
    model: str,
    resume_text: str,
    job_description: str,
    target_level: str,
    timeout: int = 60,
) -> ResumeAnalysis:
    """Analyze a resume against an optional JD and return validated structured feedback."""
    client = Groq(api_key=api_key, timeout=timeout)

    jd_block = (
        job_description.strip()
        if job_description.strip()
        else "No specific Job Description provided. Evaluate for general software/AI engineering readiness and ATS clarity."
    )

    system_prompt = (
        "You are an expert technical recruiter, ATS specialist, and career coach. "
        "Evaluate the resume objectively and output ONLY valid JSON matching the exact schema."
    )
    user_prompt = (
        f"TARGET SENIORITY: {target_level}\n\n"
        f"REQUIRED JSON SCHEMA:\n{json.dumps(SCHEMA_GUIDE, indent=2)}\n\n"
        f"JOB DESCRIPTION:\n{jd_block}\n\n"
        f"RESUME TEXT:\n{resume_text.strip()}\n\n"
        "Return ONLY valid JSON with concrete, resume-specific bullet rewrites and realistic scores."
    )

    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=1800,
        response_format={"type": "json_object"},
    )

    raw_content = completion.choices[0].message.content or "{}"
    data = json.loads(_extract_json(raw_content))
    return ResumeAnalysis.model_validate(data)


def stream_resume_coach_reply(
    api_key: str,
    model: str,
    resume_text: str,
    job_description: str,
    analysis: ResumeAnalysis | None,
    chat_history: List[Dict[str, str]],
    timeout: int = 60,
) -> Generator[str, None, None]:
    """Stream conversational follow-up coaching grounded in the uploaded resume & JD."""
    client = Groq(api_key=api_key, timeout=timeout)

    analysis_context = analysis.model_dump_json(indent=2) if analysis else "Not yet analyzed."
    system_prompt = (
        "You are a dedicated AI Career Coach & Resume Strategist. Ground every answer in the "
        "candidate's actual resume and target job description below—never invent fake experience.\n\n"
        f"--- RESUME ---\n{resume_text[:5000]}\n\n"
        f"--- JOB DESCRIPTION ---\n{job_description[:3000] or 'General Technical Role'}\n\n"
        f"--- STRUCTURED AUDIT SUMMARY ---\n{analysis_context[:3000]}"
    )

    messages = [{"role": "system", "content": system_prompt}] + [
        {"role": m["role"], "content": m["content"]}
        for m in chat_history[-12:]
        if m.get("role") in ("user", "assistant")
    ]

    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.6,
        max_tokens=900,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            yield delta
