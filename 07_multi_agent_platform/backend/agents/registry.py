"""Agent Registry managing all 7 configurable specialized agents and DB persistence."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from backend.agents.base import BaseAgent
from backend.agents.specialized import (
    CodingAgent,
    DataAnalysisAgent,
    GeneralAIAgent,
    ImageProcessingAgent,
    ResearchAgent,
    VoiceProcessingAgent,
    WritingAgent,
)
from backend.database import Database
from backend.services.ai_model_service import AIModelService
from backend.services.data_service import DataAnalysisService
from backend.services.image_service import ImageProcessingService
from backend.services.research_service import ResearchService
from backend.services.voice_service import VoiceProcessingService


class AgentRegistry:
    """Central catalog holding active agent instances and DB-backed configurations."""

    def __init__(
        self,
        db: Database,
        ai_service: AIModelService,
        image_service: ImageProcessingService,
        voice_service: VoiceProcessingService,
        research_service: ResearchService,
        data_service: DataAnalysisService,
    ) -> None:
        self.db = db
        self._agents: Dict[str, BaseAgent] = {}

        instances: List[BaseAgent] = [
            ResearchAgent(ai_service, research_service),
            CodingAgent(ai_service),
            ImageProcessingAgent(image_service),
            VoiceProcessingAgent(ai_service, voice_service),
            DataAnalysisAgent(ai_service, data_service),
            WritingAgent(ai_service),
            GeneralAIAgent(ai_service),
        ]
        for agent in instances:
            self._agents[agent.get_id()] = agent
            self.db.upsert_agent_config(agent.default_config, overwrite=False)

    def get_agent(self, agent_id: str) -> BaseAgent:
        if agent_id not in self._agents:
            raise KeyError(f"Unknown agent '{agent_id}'.")
        return self._agents[agent_id]

    def get_config(self, agent_id: str) -> Dict[str, Any]:
        cfg = self.db.get_agent_config(agent_id)
        if not cfg:
            raise KeyError(f"Agent configuration '{agent_id}' not found.")
        return cfg

    def list_agents(self) -> List[Dict[str, Any]]:
        return self.db.list_agent_configs()

    def update_agent_config(self, agent_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if agent_id not in self._agents:
            return None
        return self.db.update_agent_config(agent_id, updates)
