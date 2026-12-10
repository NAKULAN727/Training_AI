"""Token estimation, prompt compression, and extractive context budgeting."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import List, Set

# Common low-signal filler phrases found in unoptimized prompts
FILLER_PATTERNS = [
    r"\bplease\s+make\s+sure\s+to\b",
    r"\bi\s+would\s+like\s+you\s+to\b",
    r"\bcould\s+you\s+please\b",
    r"\bkindly\b",
    r"\bin\s+order\s+to\b",
    r"\bas\s+much\s+as\s+possible\b",
    r"\bit\s+is\s+very\s+important\s+that\b",
    r"\bplease\s+note\s+that\b",
    r"\bkeep\s+in\s+mind\s+that\b",
    r"\bessentially\b",
    r"\bbasically\b",
    r"\bactually\b",
]

STOPWORDS: Set[str] = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "this", "that", "these", "those", "it", "as", "into", "about", "can",
    "will", "just", "very", "also", "more", "most", "some", "such",
}


@dataclass
class OptimizationReport:
    """Detailed comparison of raw vs. token-optimized prompts."""

    mode: str
    raw_system_prompt: str
    raw_user_prompt: str
    opt_system_prompt: str
    opt_user_prompt: str
    raw_tokens: int
    opt_tokens: int
    tokens_saved: int
    reduction_pct: float
    applied_techniques: List[str] = field(default_factory=list)


def estimate_tokens(text: str) -> int:
    """Estimate LLM token count using a calibrated word/subword heuristic.

    English prose averages ~1.33 tokens per word (or ~4 characters per token).
    Using both word+punctuation chunking and char-length floor gives a reliable,
    dependency-free pre-flight estimate before calling the Hugging Face API.
    """
    if not text or not text.strip():
        return 0
    chunks = re.findall(r"\w+|[^\w\s]", text)
    word_est = sum(max(1, math.ceil(len(c) / 5)) for c in chunks)
    char_est = math.ceil(len(text.strip()) / 4)
    return max(word_est, char_est)


def normalize_whitespace(text: str) -> str:
    """Collapse redundant spaces and repeated blank lines."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned_lines: List[str] = []
    prev_blank = False
    for line in lines:
        if not line:
            if not prev_blank:
                cleaned_lines.append("")
            prev_blank = True
        else:
            cleaned_lines.append(line)
            prev_blank = False
    return "\n".join(cleaned_lines).strip()


def strip_filler_phrases(text: str) -> str:
    """Remove polite/verbose filler phrases without changing core intent."""
    result = text
    for pattern in FILLER_PATTERNS:
        result = re.sub(pattern, "", result, flags=re.IGNORECASE)
    return normalize_whitespace(result)


def _extract_keywords(text: str) -> Set[str]:
    words = re.findall(r"[a-zA-Z0-9]{3,}", text.lower())
    return {w for w in words if w not in STOPWORDS}


def prune_context_to_budget(
    context: str,
    topic_query: str,
    token_budget: int,
    aggressive: bool = False,
) -> tuple[str, bool]:
    """Select the highest-signal sentences from reference notes to fit a token budget.

    Returns (pruned_text, was_pruned).
    """
    cleaned = normalize_whitespace(context)
    if not cleaned:
        return "", False

    if estimate_tokens(cleaned) <= token_budget:
        return cleaned, False

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", cleaned) if s.strip()]
    if not sentences:
        return cleaned[: token_budget * 4], True

    query_keywords = _extract_keywords(topic_query)
    scored = []
    for idx, sent in enumerate(sentences):
        sent_words = _extract_keywords(sent)
        overlap = len(sent_words & query_keywords)
        # Slight boost for opening sentences that typically introduce definitions
        position_bonus = 0.5 if idx < 2 else 0.0
        density = overlap / max(1, len(sent_words) ** 0.5)
        score = overlap * 2.0 + density + position_bonus
        scored.append((idx, score, sent))

    # Pick highest-scoring sentences until token budget is reached
    scored_by_value = sorted(scored, key=lambda item: item[1], reverse=True)
    selected_indices: Set[int] = set()
    used_tokens = 0

    for idx, _score, sent in scored_by_value:
        sent_tokens = estimate_tokens(sent)
        if used_tokens + sent_tokens <= token_budget:
            selected_indices.add(idx)
            used_tokens += sent_tokens
        elif not selected_indices:
            # Always keep at least a truncated lead sentence if budget is tiny
            char_cap = max(60, token_budget * 3)
            sentences[idx] = sent[:char_cap].rstrip() + "..."
            selected_indices.add(idx)
            break

    # Preserve original narrative order for coherence
    kept = [sentences[i] for i in sorted(selected_indices)]
    joined = " ".join(kept) if aggressive else "\n".join(f"- {s}" for s in kept)
    return joined, True


def optimize_prompts(
    topic: str,
    content_format: str,
    tone: str,
    audience: str,
    key_points: str,
    reference_notes: str,
    max_input_tokens: int,
    max_output_tokens: int,
    mode: str = "Balanced",
) -> OptimizationReport:
    """Build both raw (unoptimized) and token-optimized prompts and compute savings."""
    raw_system = (
        "You are an experienced senior marketing strategist, technical writer, and "
        "editorial assistant. Please make sure to carefully craft high-quality, "
        "engaging, well-structured, and accurate content tailored to the target "
        "audience. It is very important that you follow the requested tone and "
        "format guidelines carefully, avoid fluff, and deliver polished output."
    )

    raw_user_parts = [
        f"I would like you to write a {content_format} about the following topic: {topic}.",
        f"Please note that the target audience is {audience}, and the tone should be {tone}.",
        f"Keep in mind that the response should stay within roughly {max_output_tokens} tokens.",
    ]
    if key_points.strip():
        raw_user_parts.append(
            f"Please make sure to cover these key points in your response:\n{key_points.strip()}"
        )
    if reference_notes.strip():
        raw_user_parts.append(
            f"Here are the full reference notes to use as background context:\n{reference_notes.strip()}"
        )
    raw_user = "\n\n".join(raw_user_parts)

    raw_tokens = estimate_tokens(raw_system) + estimate_tokens(raw_user)

    if mode == "Off":
        return OptimizationReport(
            mode=mode,
            raw_system_prompt=raw_system,
            raw_user_prompt=raw_user,
            opt_system_prompt=raw_system,
            opt_user_prompt=raw_user,
            raw_tokens=raw_tokens,
            opt_tokens=raw_tokens,
            tokens_saved=0,
            reduction_pct=0.0,
            applied_techniques=["None (Baseline unoptimized prompt)"],
        )

    techniques: List[str] = []
    aggressive = mode == "Aggressive"

    # 1. Compact telegraphic system prompt
    if aggressive:
        opt_system = f"Role: Expert writer. Format: {content_format}. Tone: {tone}. Be concise."
    else:
        opt_system = (
            f"Expert writer. Produce a {content_format} in a {tone} tone. "
            "Prioritize clarity and high signal."
        )
    techniques.append("Compact System Directive (removed polite padding)")

    # 2. Structured key-value user prompt + filler removal
    clean_topic = strip_filler_phrases(topic)
    clean_points = strip_filler_phrases(key_points)
    if clean_points and aggressive:
        # Convert multiline bullets to semicolon-separated compact list
        bullet_items = [
            re.sub(r"^[-*•]\s*", "", line).strip()
            for line in clean_points.splitlines()
            if line.strip()
        ]
        clean_points = "; ".join(bullet_items)

    base_lines = [
        f"Topic: {clean_topic}",
        f"Audience: {audience.strip()}",
        f"MaxOutputTokens: ~{max_output_tokens}",
    ]
    if clean_points:
        base_lines.append(f"Points: {clean_points}")

    # 3. Extractive context pruning against remaining input token budget
    base_tokens = estimate_tokens(opt_system) + estimate_tokens("\n".join(base_lines))
    remaining_budget = max(40, max_input_tokens - base_tokens)

    cleaned_notes = strip_filler_phrases(reference_notes)
    if cleaned_notes:
        pruned_notes, was_pruned = prune_context_to_budget(
            context=cleaned_notes,
            topic_query=f"{topic} {key_points}",
            token_budget=remaining_budget,
            aggressive=aggressive,
        )
        base_lines.append(f"Context:\n{pruned_notes}" if not aggressive else f"Context: {pruned_notes}")
        if was_pruned:
            techniques.append(
                f"Extractive Context Pruning (kept top-relevance sentences within {remaining_budget} token budget)"
            )
        else:
            techniques.append("Whitespace & Filler Normalization on Reference Notes")

    techniques.append("Key-Value Schema Prompting (replaced verbose prose instructions)")
    if aggressive:
        techniques.append("Inline Bullet Compression (collapsed multiline bullets)")

    opt_user = "\n".join(base_lines)
    opt_tokens = estimate_tokens(opt_system) + estimate_tokens(opt_user)
    saved = max(0, raw_tokens - opt_tokens)
    pct = round((saved / raw_tokens) * 100, 1) if raw_tokens > 0 else 0.0

    return OptimizationReport(
        mode=mode,
        raw_system_prompt=raw_system,
        raw_user_prompt=raw_user,
        opt_system_prompt=opt_system,
        opt_user_prompt=opt_user,
        raw_tokens=raw_tokens,
        opt_tokens=opt_tokens,
        tokens_saved=saved,
        reduction_pct=pct,
        applied_techniques=techniques,
    )
