"""The single way in to the query engine."""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from mcp.server import MCPServer
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from inventory_agent.db import tables
from inventory_agent.query.clients.base import (
    LLMClient,
    LLMError,
    Message,
    ToolCall,
    ToolResult,
)
from inventory_agent.query.prompt import PromptBuilder
from inventory_agent.query.tool_client import ToolClient

logger = logging.getLogger(__name__)


@dataclass
class ToolUse:
    tool: str
    arguments: dict[str, Any]
    failed: bool


@dataclass
class Answer:
    text: str
    status: Literal["answered", "stopped", "failed"]
    model: str
    tool_calls: list[ToolUse] = field(default_factory=list)
    tokens: int = 0
    seconds: float = 0


class QueryFacade:
    def __init__(
        self,
        llm: LLMClient,
        server: MCPServer | str,
        max_tool_calls: int = 8,
        log: Callable[[str, Answer], None] | None = None,
    ):
        self.llm = llm
        self.server = server
        self.max_tool_calls = max_tool_calls
        self.log = log
        self.prompt_builder = PromptBuilder()

    async def run(self, question: str, conversation: list[Message] | None = None) -> Answer:
        """Answer one question. Pass the same `conversation` list again for a follow-up."""
        started = time.monotonic()
        conversation = [] if conversation is None else conversation
        before = len(conversation)
        conversation.append(question)
        answer = Answer("", "answered", self.llm.model)
        async with ToolClient(self.server) as client:
            # Caught in here, because the MCP client would wrap it in another exception.
            try:
                await self._answer(answer, conversation, client)
            except LLMError as error:
                answer.text, answer.status = str(error), "failed"
        if answer.status == "failed":
            # A follow-up must not build on a question that has no answer.
            del conversation[before:]
        answer.seconds = round(time.monotonic() - started, 2)
        if self.log:
            self.log(question, answer)
        return answer

    async def _answer(
        self, answer: Answer, conversation: list[Message], client: ToolClient
    ) -> None:
        described = await client.call(ToolCall("describe_data", {}))
        if described.failed:
            raise LLMError(described.text)
        instructions = self.prompt_builder.build_prompt(json.loads(described.text))
        tools = await client.list()
        while True:
            allowed = tools if len(answer.tool_calls) < self.max_tool_calls else []
            step = await self.llm.next_step(instructions, conversation, allowed)
            answer.tokens += step.tokens
            answer.model = step.model or answer.model
            if not allowed:
                answer.status = "stopped"
            if not step.calls or not allowed:
                if not step.text:
                    raise LLMError("The AI gave no answer. Try asking in another way.")
                answer.text = step.text
                conversation.append(step)
                return
            conversation.append(step)
            conversation.append(await self._call_tools(answer, step.calls, client))

    async def _call_tools(
        self, answer: Answer, calls: list[ToolCall], client: ToolClient
    ) -> list[ToolResult]:
        results = []
        for call in calls:
            if len(answer.tool_calls) >= self.max_tool_calls:
                text = "Not run: too many tool calls. Answer with what you have."
                results.append(ToolResult(call, text, failed=True))
                continue
            result = await client.call(call)
            answer.tool_calls.append(ToolUse(call.name, call.arguments, result.failed))
            results.append(result)
        return results


def log_to(engine: Engine) -> Callable[[str, Answer], None]:
    """Saves every question in `question_log`."""

    def log(question: str, answer: Answer) -> None:
        row = asdict(answer)
        row["answer"] = row.pop("text")
        try:
            with engine.begin() as connection:
                connection.execute(tables.question_log.insert().values(question=question, **row))
        except SQLAlchemyError as error:
            # An answer is worth more than its log entry.
            logger.error("The question was not logged", exc_info=error)

    return log
