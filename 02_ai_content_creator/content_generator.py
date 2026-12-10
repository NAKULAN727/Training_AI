"""Content generation pipeline using Hugging Face InferenceClient."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from huggingface_hub import InferenceClient

from token_optimizer import OptimizationReport

CONTENT_FORMATS: Dict[str, dict] = {
    "Technical Blog Post": {"default_max_tokens": 550, "desc": "Structured article with headings & takeaways"},
    "LinkedIn Post": {"default_max_tokens": 260, "desc": "Punchy hook, scannable insights, CTA"},
    "Executive Email": {"default_max_tokens": 280, "desc": "Subject line, crisp summary, action items"},
    "API / Feature Summary": {"default_max_tokens": 350, "desc": "Concise overview, capabilities, usage notes"},
    "Social Media Thread": {"default_max_tokens": 320, "desc": "Numbered 4-5 post educational thread"},
}

TONES = ["Professional", "Educational", "Persuasive", "Technical", "Concise"]

SAMPLE_VERBOSE_NOTES = (
    "In modern large language model applications, every single word, punctuation mark, "
    "and formatting character gets broken down into tokens before being processed by the neural network. "
    "Please note that unnecessary polite filler phrases like 'please could you kindly make sure' add zero "
    "semantic value while still consuming input token budget and increasing latency.\n\n"
    "Furthermore, many developers accidentally paste entire multi-page PDFs or log files directly into the "
    "prompt without filtering out irrelevant paragraphs. On the other hand, extractive context pruning scores "
    "each sentence by keyword relevance to the user's topic and retains only the highest-signal facts. "
    "Additionally, switching from verbose paragraph instructions to compact key-value prompt templates often "
    "reduces prompt token counts by 30% to 55% with no loss in generation quality.\n\n"
    "Finally, setting explicit max_tokens caps per content format prevents runaway completions and keeps "
    "API costs predictable across production workloads. Remember that yesterday's team lunch was at 1 PM "
    "and the office coffee machine was recently serviced on Tuesday afternoon."
)


@dataclass
class GenerationResult:
    """Generated content together with estimated and API-reported token usage."""

    content: str
    report: OptimizationReport
    api_prompt_tokens: Optional[int] = None
    api_completion_tokens: Optional[int] = None
    api_total_tokens: Optional[int] = None


def generate_optimized_content(
    api_key: str,
    model: str,
    report: OptimizationReport,
    max_output_tokens: int,
    temperature: float = 0.65,
    timeout: int = 60,
) -> GenerationResult:
    """Send the optimized prompt to Hugging Face and return content + usage stats."""
    client = InferenceClient(api_key=api_key, timeout=timeout)
    response = client.chat_completion(
        model=model,
        messages=[
            {"role": "system", "content": report.opt_system_prompt},
            {"role": "user", "content": report.opt_user_prompt},
        ],
        max_tokens=max_output_tokens,
        temperature=temperature,
    )

    content = response.choices[0].message.content or ""
    usage = getattr(response, "usage", None)

    return GenerationResult(
        content=content.strip(),
        report=report,
        api_prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
        api_completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
        api_total_tokens=getattr(usage, "total_tokens", None) if usage else None,
    )
