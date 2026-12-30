"""Google Gemini."""

import time
from typing import Any

import httpx2
from google import genai
from google.genai import errors, types

from inventory_agent.query.clients.base import LLMClient, LLMError, Message, Step, Tool, ToolCall

DEFAULT_MODEL = "gemini-3.8-flash"
# Tried in this order when the chosen model is unavailable, which Google's often are for a while.
SPARE_MODELS = ("gemini-3.6-flash", "gemini-3.5-flash-lite")
# How long to leave a model alone after that, so that not every question has to wait for it.
REST_SECONDS = 300
# Google's documented stand-in for a signature that another model made.
NO_SIGNATURE = b"skip_thought_signature_validator"
# Stopping for any other reason means that the reply is cut off or was refused.
FINISHED = (None, types.FinishReason.STOP)


class GeminiClient(LLMClient):
    def __init__(self, api_key: str, model: str | None = None, base_url: str | None = None):
        self.model = model or DEFAULT_MODEL
        self._models = [self.model, *(name for name in SPARE_MODELS if name != self.model)]
        self._resting: dict[str, float] = {}  # model: when to try it again
        self._client = genai.Client(
            api_key=api_key,
            enterprise=False,  # whatever Google's environment variables say
            http_options=types.HttpOptions(
                base_url=base_url,
                timeout=60_000,  # milliseconds
                retry_options=types.HttpRetryOptions(attempts=2, max_delay=5),
            ),
        )

    async def next_step(
        self, instructions: str, conversation: list[Message], tools: list[Tool]
    ) -> Step:
        declarations = [
            types.FunctionDeclaration(
                name=tool.name,
                description=tool.description,
                parameters_json_schema=simplify(tool.schema),
            )
            for tool in tools
        ]
        config = types.GenerateContentConfig(
            system_instruction=instructions,
            tools=[types.Tool(function_declarations=declarations)] if tools else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        now = time.monotonic()
        ready = [name for name in self._models if self._resting.get(name, 0) <= now]
        for model in ready or self._models:
            try:
                response = await self._client.aio.models.generate_content(
                    model=model,
                    contents=[_content(message, model) for message in conversation],
                    config=config,
                )
                return _step(response, model)
            except errors.APIError as error:
                problem = LLMError(self._explain(error, model))
                # Limits and outages are per model, so another one may still work.
                if error.code != 429 and (error.code or 0) < 500:
                    raise problem from error
            except httpx2.TimeoutException:
                problem = LLMError("Gemini took too long to answer. Try again in a few minutes.")
            except httpx2.HTTPError as error:
                raise LLMError(
                    "Gemini could not be reached. Check the internet connection."
                ) from error
            self._resting[model] = time.monotonic() + REST_SECONDS
        raise problem

    def _explain(self, error: errors.APIError, model: str) -> str:
        if error.code in (401, 403) or "API key" in (error.message or ""):
            return "Gemini did not accept the API key. Check INVENTORY_GEMINI_API_KEY in .env."
        if error.code == 404:
            return f"Gemini has no model called {model}. Check INVENTORY_LLM_MODEL in .env."
        if error.code == 429:
            return "Gemini's usage limit for this API key is reached. Wait a while, then try again."
        if error.code and error.code >= 500:
            return "Gemini's models are all overloaded right now. Try again in a few minutes."
        return f"Gemini refused the request: {error.message}"


def _content(message: Message, model: str) -> types.Content:
    if isinstance(message, str):
        return types.Content(role="user", parts=[types.Part(text=message)])
    if isinstance(message, Step):
        # Unchanged, because it can carry signatures that the model checks.
        return message.raw if message.model == model else _without_signatures(message.raw)
    return types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=result.call.id,
                    name=result.call.name,
                    response={"error" if result.failed else "output": result.text},
                )
            )
            for result in message
        ],
    )


def _without_signatures(content: types.Content) -> types.Content:
    """A reply from one model, in the form that another one accepts."""
    parts = [
        part.model_copy(update={"thought_signature": NO_SIGNATURE if part.function_call else None})
        for part in content.parts or []
        if not part.thought
    ]
    return types.Content(role=content.role, parts=parts)


def _step(response: types.GenerateContentResponse, model: str) -> Step:
    if not response.candidates:
        raise LLMError("Gemini declined to answer this question.")
    candidate = response.candidates[0]
    if candidate.finish_reason not in FINISHED:
        raise LLMError(f"Gemini stopped before it finished ({candidate.finish_reason.value}).")
    parts = (candidate.content and candidate.content.parts) or []
    usage = response.usage_metadata
    return Step(
        text="".join(part.text for part in parts if part.text and not part.thought).strip(),
        calls=[
            ToolCall(part.function_call.name, part.function_call.args or {}, part.function_call.id)
            for part in parts
            if part.function_call
        ],
        tokens=(usage and usage.total_token_count) or 0,
        raw=candidate.content,
        model=model,
    )


def simplify(schema: Any) -> Any:
    """Keep to the parts of JSON Schema that Gemini documents.

    An optional argument arrives as "this type or null", and is written as just the type: Gemini
    leaves out what it does not need.
    """
    if isinstance(schema, list):
        return [simplify(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    if options := schema.get("anyOf"):
        real = [option for option in options if option.get("type") != "null"]
        if len(real) == 1:
            rest = {key: value for key, value in schema.items() if key != "anyOf"}
            return simplify({**real[0], **rest})
    result = {}
    for key, value in schema.items():
        if key == "properties":
            result[key] = {name: simplify(item) for name, item in value.items()}
        elif key not in ("title", "default", "additionalProperties"):
            result[key] = simplify(value)
    return result
