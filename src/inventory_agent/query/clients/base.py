"""What every AI provider's client does, in terms that belong to no provider."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class LLMError(Exception):
    """The AI service could not answer. The message is safe to show."""


@dataclass
class Tool:
    name: str
    description: str
    schema: dict[str, Any]  # JSON Schema of the arguments


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str | None = None


@dataclass
class ToolResult:
    call: ToolCall
    text: str
    failed: bool = False


@dataclass
class Step:
    """One reply from the AI: either tools to call, or the answer in `text`."""

    text: str
    calls: list[ToolCall] = field(default_factory=list)
    tokens: int = 0
    # The provider's own version of the reply. It must be sent back unchanged.
    raw: Any = None
    model: str | None = None  # the one that wrote it, if not always the client's own


# A conversation is a list of questions (str), replies (Step) and tool results (list[ToolResult]).
Message = str | Step | list[ToolResult]


class LLMClient(ABC):
    model: str

    @abstractmethod
    async def next_step(
        self, instructions: str, conversation: list[Message], tools: list[Tool]
    ) -> Step:
        """The AI's next reply. With no tools, it has to answer."""
