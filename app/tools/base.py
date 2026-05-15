"""Base abstractions for all tools."""

from abc import ABC, abstractmethod
from typing import Any, Dict

from pydantic import BaseModel, Field


class ToolResult(BaseModel):
    """Standardized tool execution result."""

    tool_name: str = Field(..., description="Name of the tool that ran.")
    success: bool = Field(..., description="Whether the tool completed successfully.")
    data: Dict[str, Any] = Field(
        default_factory=dict, description="Structured payload returned by the tool."
    )
    error: str = Field(default="", description="Error message when execution fails.")


class BaseTool(ABC):
    """Abstract base class for all external or internal tools."""

    def __init__(self, name: str, description: str) -> None:
        self.name = name
        self.description = description

    @abstractmethod
    async def run(self, **kwargs: Any) -> ToolResult:
        """Execute the tool with keyword arguments."""

        raise NotImplementedError
