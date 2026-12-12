"""Base agent abstractions, shared execution context, and standardized result models."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class AgentResult:
    """Standardized response returned by any specialized agent."""

    agent_id: str
    agent_name: str
    status: str  # "completed" | "failed"
    output_text: str
    structured: Dict[str, Any] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    duration_ms: int = 0
    error_message: Optional[str] = None


@dataclass
class AgentContext:
    """Input payload and upstream agent handoff state passed into each agent."""

    user_id: str
    prompt: str
    history: List[Dict[str, str]] = field(default_factory=list)
    attached_files: List[Dict[str, Any]] = field(default_factory=list)
    inline_csv: str = ""
    prior_outputs: List[AgentResult] = field(default_factory=list)
    options: Dict[str, Any] = field(default_factory=dict)

    def files_by_category(self, category: str) -> List[Dict[str, Any]]:
        return [f for f in self.attached_files if f.get("file_category") == category]

    def format_prior_context(self) -> str:
        """Render outputs from preceding agents for agent-to-agent communication."""
        completed = [r for r in self.prior_outputs if r.status == "completed" and r.output_text.strip()]
        if not completed:
            return ""
        sections = []
        for res in completed:
            sections.append(f"### Output from {res.agent_name} ({res.agent_id})\n{res.output_text.strip()}")
        return "\n\n".join(sections)


class BaseAgent(ABC):
    """Abstract base class for all configurable platform agents."""

    default_config: Dict[str, Any]

    def get_id(self) -> str:
        return self.default_config["agent_id"]

    async def execute_timed(self, ctx: AgentContext, runtime_cfg: Dict[str, Any]) -> AgentResult:
        """Run agent execution while measuring wall-clock latency."""
        started = time.perf_counter()
        try:
            result = await self.run(ctx, runtime_cfg)
            if result.duration_ms == 0:
                result.duration_ms = int((time.perf_counter() - started) * 1000)
            return result
        except Exception as exc:  # noqa: BLE001
            elapsed = int((time.perf_counter() - started) * 1000)
            return AgentResult(
                agent_id=runtime_cfg["agent_id"],
                agent_name=runtime_cfg["name"],
                status="failed",
                output_text="",
                duration_ms=elapsed,
                error_message=str(exc),
            )

    @abstractmethod
    async def run(self, ctx: AgentContext, runtime_cfg: Dict[str, Any]) -> AgentResult:
        """Execute the agent's specialized task."""
