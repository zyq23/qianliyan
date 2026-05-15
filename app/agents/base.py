"""Base abstractions for all agents."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from app.schemas.task_card import RunState
from app.tools.base import BaseTool


class AgentResult(BaseModel):
    """Standardized return object for all agents."""

    agent_name: str = Field(..., description="Name of the agent that ran.")
    success: bool = Field(..., description="Whether the agent completed successfully.")
    updated_fields: List[str] = Field(
        default_factory=list,
        description="RunState fields that were added or changed by the agent.",
    )
    messages: List[str] = Field(
        default_factory=list, description="Execution notes for logs or debugging."
    )
    next_node: Optional[str] = Field(
        default=None, description="Suggested next workflow node."
    )


class BaseAgent(ABC):
    """Abstract base class shared by every specialized agent.

    Each agent receives the shared workflow state, performs one focused job,
    and returns a structured AgentResult instead of free-form text.
    """

    def __init__(
        self, name: str, description: str, tools: Optional[List[BaseTool]] = None
    ) -> None:
        self.name = name
        self.description = description
        self.tools = tools or []
        self.tool_map: Dict[str, BaseTool] = {tool.name: tool for tool in self.tools}

    def get_tool(self, tool_name: str) -> BaseTool:
        """Return a registered tool by name."""

        if tool_name not in self.tool_map:
            raise KeyError(
                "Tool '{0}' is not registered on agent '{1}'.".format(
                    tool_name, self.name
                )
            )
        return self.tool_map[tool_name]

    @abstractmethod
    async def run(self, state: RunState) -> AgentResult:
        """Execute the agent's main responsibility."""

        raise NotImplementedError
