"""Base LLM client abstractions."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class LLMMessage(BaseModel):
    """Chat message passed to an LLM backend."""

    role: str = Field(..., description="Message role such as system/user/assistant.")
    content: str = Field(..., description="Message content.")


class LLMResponse(BaseModel):
    """Normalized LLM response."""

    content: str = Field(..., description="Generated content.")
    raw: Dict[str, object] = Field(
        default_factory=dict, description="Raw metadata returned by the backend."
    )


class BaseLLMClient(ABC):
    """Abstract chat-completion style client."""

    @abstractmethod
    async def generate(self, messages: List[LLMMessage]) -> LLMResponse:
        """Generate one assistant response for the given message history."""

        raise NotImplementedError
