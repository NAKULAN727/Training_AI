"""Centralized Multi-Agent Orchestrator supporting Single, Parallel, and Sequential execution."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any, Dict, List, Optional

from backend.agents.base import AgentContext, AgentResult
from backend.agents.registry import AgentRegistry
from backend.database import Database, utc_now
from backend.services.ai_model_service import AIModelService
from backend.services.conversation_service import ConversationService
from backend.services.execution_monitor import ExecutionMonitor

logger = logging.getLogger("multi_agent_platform.orchestrator")

# Natural pipeline order when chaining perception -> analysis -> synthesis sequentially
SEQUENTIAL_PRIORITY: Dict[str, int] = {
    "voice": 1,
    "image": 2,
    "data": 3,
    "research": 4,
    "coding": 5,
    "general": 6,
    "writing": 7,
}


class AgentOrchestrator:
    """Coordinates agent execution, handoffs, failure isolation, synthesis, and live events."""

    def __init__(
        self,
        db: Database,
        registry: AgentRegistry,
        ai_service: AIModelService,
        conv_service: ConversationService,
        monitor: ExecutionMonitor,
    ) -> None:
        self.db = db
        self.registry = registry
        self.ai = ai_service
        self.convs = conv_service
        self.monitor = monitor

    def validate_selection(self, selected_agents: List[str], mode: str) -> List[str]:
        if mode not in ("single", "parallel", "sequential"):
            raise ValueError("Execution mode must be 'single', 'parallel', or 'sequential'.")
        if not selected_agents:
            raise ValueError("Select at least one AI agent to execute.")

        deduped = list(dict.fromkeys(selected_agents))
        for aid in deduped:
            cfg = self.registry.get_config(aid)
            if not cfg["enabled"]:
                raise ValueError(f"Agent '{cfg['name']}' is currently disabled in settings.")

        if mode == "single" and len(deduped) > 1:
            return [deduped[0]]
        return deduped

    def create_execution_record(
        self,
        user_id: str,
        prompt: str,
        selected_agents: List[str],
        mode: str,
        conversation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        agents = self.validate_selection(selected_agents, mode)
        conv = self.convs.ensure_conversation(user_id, conversation_id, initial_prompt=prompt)
        self.convs.record_user_message(
            conv["id"],
            prompt,
            metadata={"mode": mode, "selected_agents": agents},
        )
        execution_id = f"exec_{uuid.uuid4().hex[:12]}"
        self.db.create_execution(
            execution_id=execution_id,
            user_id=user_id,
            conversation_id=conv["id"],
            mode=mode,
            prompt=prompt,
            selected_agents=agents,
        )
        return {
            "execution_id": execution_id,
            "conversation_id": conv["id"],
            "selected_agents": agents,
            "mode": mode,
        }

    async def _synthesize_outputs(
        self,
        prompt: str,
        mode: str,
        results: List[AgentResult],
    ) -> tuple[str, int, int, int]:
        """Combine outputs from multiple agents into one cohesive executive response."""
        succeeded = [r for r in results if r.status == "completed" and r.output_text.strip()]
        if not succeeded:
            errors = "; ".join(f"{r.agent_name}: {r.error_message}" for r in results if r.error_message)
            return f"All selected agents failed to complete.\n\nDetails: {errors}", 0, 0, 0

        if len(succeeded) == 1:
            return succeeded[0].output_text, 0, 0, 0

        agent_blocks = "\n\n".join(
            f"--- {r.agent_name.upper()} ({r.agent_id}) ---\n{r.output_text}"
            for r in succeeded
        )
        synth_messages = [
            {
                "role": "system",
                "content": (
                    "You are the Central Multi-Agent Orchestrator. Combine the specialized agent "
                    "outputs below into one clear, non-redundant, executive final response that "
                    "directly answers the user's request."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"EXECUTION MODE: {mode}\n"
                    f"ORIGINAL USER PROMPT:\n{prompt}\n\n"
                    f"AGENT OUTPUTS:\n{agent_blocks}"
                ),
            },
        ]
        try:
            comp = await self.ai.chat_completion(messages=synth_messages, temperature=0.3, max_tokens=1400)
            return comp.content, comp.prompt_tokens, comp.completion_tokens, comp.total_tokens
        except Exception:  # noqa: BLE001 - fall back to concatenated sections if synthesis fails
            combined = "\n\n---\n\n".join(f"### {r.agent_name}\n{r.output_text}" for r in succeeded)
            return combined, 0, 0, 0

    async def run_execution(
        self,
        execution_id: str,
        user_id: str,
        conversation_id: str,
        prompt: str,
        selected_agents: List[str],
        mode: str,
        file_ids: Optional[List[str]] = None,
        inline_csv: str = "",
        options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute selected agents in single, parallel, or sequential mode with live events."""
        started_perf = time.perf_counter()
        logs: List[Dict[str, Any]] = []

        def add_log(level: str, message: str, agent_id: Optional[str] = None) -> Dict[str, Any]:
            entry = {"timestamp": utc_now(), "level": level, "agent_id": agent_id, "message": message}
            logs.append(entry)
            return entry

        # Order agents naturally for sequential pipelines unless caller fixed order
        ordered_agents = list(selected_agents)
        if mode == "sequential" and not (options or {}).get("preserve_order"):
            ordered_agents.sort(key=lambda aid: SEQUENTIAL_PRIORITY.get(aid, 99))

        attached_files: List[Dict[str, Any]] = []
        for fid in file_ids or []:
            rec = self.db.get_uploaded_file(fid, user_id=user_id)
            if rec:
                attached_files.append(rec)

        history = self.convs.get_recent_history(conversation_id, user_id, limit=10)
        # Exclude the just-saved current user turn from prior history list
        if history and history[-1].get("role") == "user" and history[-1].get("content") == prompt:
            history = history[:-1]

        self.db.update_execution(execution_id, status="running", logs=logs)
        await self.monitor.publish(
            execution_id,
            {
                "type": "execution_started",
                "execution_id": execution_id,
                "mode": mode,
                "agents": ordered_agents,
                "log": add_log("INFO", f"Started {mode} workflow for {len(ordered_agents)} agent(s)."),
            },
        )

        # Pre-create queued agent_response rows
        resp_ids: Dict[str, str] = {}
        configs: Dict[str, Dict[str, Any]] = {}
        for idx, aid in enumerate(ordered_agents, start=1):
            cfg = self.registry.get_config(aid)
            configs[aid] = cfg
            rid = f"aresp_{uuid.uuid4().hex[:12]}"
            resp_ids[aid] = rid
            self.db.upsert_agent_response(
                resp_id=rid,
                execution_id=execution_id,
                agent_id=aid,
                agent_name=cfg["name"],
                step_order=idx,
                status="queued",
            )
            await self.monitor.publish(
                execution_id,
                {
                    "type": "agent_status",
                    "execution_id": execution_id,
                    "agent_id": aid,
                    "agent_name": cfg["name"],
                    "status": "queued",
                    "step_order": idx,
                },
            )

        async def _execute_one(aid: str, step_idx: int, ctx: AgentContext) -> AgentResult:
            cfg = configs[aid]
            rid = resp_ids[aid]
            started_ts = utc_now()
            self.db.upsert_agent_response(
                resp_id=rid,
                execution_id=execution_id,
                agent_id=aid,
                agent_name=cfg["name"],
                step_order=step_idx,
                status="running",
                started_at=started_ts,
            )
            await self.monitor.publish(
                execution_id,
                {
                    "type": "agent_status",
                    "execution_id": execution_id,
                    "agent_id": aid,
                    "agent_name": cfg["name"],
                    "status": "running",
                    "step_order": step_idx,
                    "log": add_log("INFO", f"Running {cfg['name']} ({cfg['provider']}/{cfg['model']})", aid),
                },
            )

            agent = self.registry.get_agent(aid)
            res = await agent.execute_timed(ctx, cfg)
            completed_ts = utc_now()

            self.db.upsert_agent_response(
                resp_id=rid,
                execution_id=execution_id,
                agent_id=aid,
                agent_name=cfg["name"],
                step_order=step_idx,
                status=res.status,
                output_text=res.output_text,
                structured_data=res.structured,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                total_tokens=res.total_tokens,
                duration_ms=res.duration_ms,
                error_message=res.error_message,
                completed_at=completed_ts,
            )
            log_lvl = "INFO" if res.status == "completed" else "ERROR"
            log_msg = (
                f"{cfg['name']} completed in {res.duration_ms}ms ({res.total_tokens} tokens)"
                if res.status == "completed"
                else f"{cfg['name']} failed: {res.error_message}"
            )
            await self.monitor.publish(
                execution_id,
                {
                    "type": "agent_status",
                    "execution_id": execution_id,
                    "agent_id": aid,
                    "agent_name": cfg["name"],
                    "status": res.status,
                    "step_order": step_idx,
                    "duration_ms": res.duration_ms,
                    "total_tokens": res.total_tokens,
                    "output_text": res.output_text,
                    "structured": res.structured,
                    "error_message": res.error_message,
                    "log": add_log(log_lvl, log_msg, aid),
                },
            )
            return res

        results: List[AgentResult] = []
        base_ctx = AgentContext(
            user_id=user_id,
            prompt=prompt,
            history=history,
            attached_files=attached_files,
            inline_csv=inline_csv,
            options=options or {},
        )

        if mode == "parallel":
            tasks = [
                _execute_one(aid, idx, base_ctx)
                for idx, aid in enumerate(ordered_agents, start=1)
            ]
            results = list(await asyncio.gather(*tasks))
        else:
            # Single or Sequential mode: accumulate prior_outputs for true agent-to-agent handoff
            accumulated: List[AgentResult] = []
            for idx, aid in enumerate(ordered_agents, start=1):
                step_ctx = AgentContext(
                    user_id=user_id,
                    prompt=prompt,
                    history=history,
                    attached_files=attached_files,
                    inline_csv=inline_csv,
                    prior_outputs=list(accumulated),
                    options=options or {},
                )
                step_res = await _execute_one(aid, idx, step_ctx)
                accumulated.append(step_res)
                results.append(step_res)

        await self.monitor.publish(
            execution_id,
            {
                "type": "synthesizing",
                "execution_id": execution_id,
                "log": add_log("INFO", "Synthesizing final orchestrated response..."),
            },
        )

        final_output, s_pt, s_ct, s_tt = await self._synthesize_outputs(prompt, mode, results)
        total_pt = sum(r.prompt_tokens for r in results) + s_pt
        total_ct = sum(r.completion_tokens for r in results) + s_ct
        total_tt = sum(r.total_tokens for r in results) + s_tt
        total_duration = int((time.perf_counter() - started_perf) * 1000)

        succeeded_count = sum(1 for r in results if r.status == "completed")
        if succeeded_count == 0:
            overall_status = "failed"
        elif succeeded_count < len(results):
            overall_status = "partial"
        else:
            overall_status = "completed"

        add_log("INFO", f"Execution finished with status '{overall_status}' in {total_duration}ms.")

        self.db.update_execution(
            execution_id=execution_id,
            status=overall_status,
            final_output=final_output,
            total_prompt_tokens=total_pt,
            total_completion_tokens=total_ct,
            total_tokens=total_tt,
            duration_ms=total_duration,
            logs=logs,
            completed=True,
        )

        self.convs.record_assistant_message(
            conversation_id=conversation_id,
            content=final_output,
            execution_id=execution_id,
            agent_id=",".join(ordered_agents),
            metadata={
                "mode": mode,
                "status": overall_status,
                "total_tokens": total_tt,
                "duration_ms": total_duration,
            },
        )

        execution_snapshot = self.db.get_execution(execution_id, user_id=user_id)
        await self.monitor.publish(
            execution_id,
            {
                "type": "execution_completed",
                "execution_id": execution_id,
                "status": overall_status,
                "execution": execution_snapshot,
            },
        )
        return execution_snapshot or {}
