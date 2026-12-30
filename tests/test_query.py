"""The query engine, with a scripted AI in place of a real one."""

import asyncio
import base64
import json
import threading
from datetime import date
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from inventory_agent import cli
from inventory_agent.config import Settings
from inventory_agent.query.clients.base import LLMClient, LLMError, Step, Tool, ToolCall, ToolResult
from inventory_agent.query.clients.factory import LLMClientFactory
from inventory_agent.query.clients.gemini import GeminiClient, simplify
from inventory_agent.query.facade import QueryFacade
from inventory_agent.setup import write_env

DESCRIPTION = {
    "sales_first_day": "2013-01-01",
    "sales_last_day": "2017-08-15",
    "forecast_last_day": "2017-11-15",
    "families": ["DAIRY", "EGGS"],
}


@pytest.fixture
def server():
    server = MCPServer("test")

    @server.tool()
    def describe_data() -> dict:
        return DESCRIPTION

    @server.tool()
    def add(a: int, b: int = 1) -> dict:
        if a < 0:
            raise ToolError("a is negative")
        return {"sum": a + b}

    return server


class Script(LLMClient):
    """Gives the replies in order, and keeps what it was sent."""

    model = "script"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent = []

    async def next_step(self, instructions, conversation, tools):
        self.sent.append((instructions, list(conversation), [tool.name for tool in tools]))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            return Step(reply, tokens=5)
        return Step("", [ToolCall("add", arguments) for arguments in reply], tokens=10)


def ask(llm, server, question="How much?", **options):
    return asyncio.run(QueryFacade(llm, server, **options).run(question))


def test_the_ai_gets_the_results_of_the_tools_it_picks(server):
    logged = []
    llm = Script([{"a": 1, "b": 2}, {"a": 5}], "Three and six.")
    answer = ask(llm, server, log=lambda question, answer: logged.append((question, answer)))
    assert (answer.text, answer.status, answer.tokens) == ("Three and six.", "answered", 15)
    assert [use.arguments for use in answer.tool_calls] == [{"a": 1, "b": 2}, {"a": 5}]
    results = llm.sent[1][1][-1]
    assert [json.loads(result.text) for result in results] == [{"sum": 3}, {"sum": 6}]
    assert "add" in llm.sent[0][2]
    assert logged == [("How much?", answer)]


def test_instructions_say_what_the_data_covers(server):
    llm = Script("Hello.")
    ask(llm, server)
    instructions = llm.sent[0][0]
    assert f"Today is {date.today()}, but the sales end on 2017-08-15" in instructions
    assert "- families: DAIRY; EGGS" in instructions


def test_a_failed_tool_is_explained_to_the_ai(server):
    llm = Script([{"a": -1}], [{"a": "x"}], "Sorry.")
    answer = ask(llm, server)
    assert [use.failed for use in answer.tool_calls] == [True, True]
    assert "a is negative" in llm.sent[1][1][-1][0].text
    assert answer.status == "answered"


def test_tool_calls_are_limited(server):
    llm = Script([{"a": 1}, {"a": 2}, {"a": 3}], "Only two.")
    answer = ask(llm, server, max_tool_calls=2)
    assert len(answer.tool_calls) == 2
    assert [result.failed for result in llm.sent[1][1][-1]] == [False, False, True]
    assert llm.sent[1][2] == []  # no tools left, so it has to answer
    assert (answer.text, answer.status) == ("Only two.", "stopped")


def test_a_follow_up_remembers_the_answer_but_not_a_failure(server):
    llm = Script("First.", LLMError("Busy."), "Second.")
    facade, conversation = QueryFacade(llm, server), []

    async def chat():
        return [await facade.run(question, conversation) for question in ("a", "b", "c")]

    answers = asyncio.run(chat())
    assert [answer.status for answer in answers] == ["answered", "failed", "answered"]
    assert answers[1].text == "Busy."
    assert [m if isinstance(m, str) else m.text for m in conversation] == [
        "a",
        "First.",
        "c",
        "Second.",
    ]


@pytest.fixture
def gemini():
    """A stand-in for Google's server. It checks nothing, and keeps what it was sent."""
    replies, sent = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            sent.append((self.path, json.loads(body)))
            status, reply = replies.pop(0)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = GeminiClient("key", base_url=f"http://127.0.0.1:{server.server_port}")
    yield client, replies, sent
    server.shutdown()


def reply(*parts, reason="STOP"):
    content = {"role": "model", "parts": list(parts)}
    usage = {"totalTokenCount": 7}
    return 200, {
        "candidates": [{"content": content, "finishReason": reason}],
        "usageMetadata": usage,
    }


ADD = Tool("add", "Adds.", {"type": "object", "properties": {"a": {"type": "integer"}}})


def test_gemini_calls_a_tool_and_gets_its_own_reply_back(gemini):
    client, replies, sent = gemini
    call = {
        "functionCall": {"id": "1", "name": "add", "args": {"a": 1}},
        "thoughtSignature": "c2ln",
    }
    replies += [reply(call), reply({"text": "hm", "thought": True}, {"text": "Two."})]

    async def talk():
        conversation = ["How much?"]
        step = await client.next_step("Be brief.", conversation, [ADD])
        conversation += [step, [ToolResult(step.calls[0], '{"sum": 2}')]]
        return step, await client.next_step("Be brief.", conversation, [])

    step, last = asyncio.run(talk())
    assert step.calls == [ToolCall("add", {"a": 1}, "1")]
    assert (last.text, last.calls, last.tokens) == ("Two.", [], 7)
    path, first = sent[0]
    assert "gemini-3.8-flash:generateContent" in path
    assert first["systemInstruction"]["parts"][0]["text"] == "Be brief."
    declaration = first["tools"][0]["functionDeclarations"][0]
    assert declaration["parameters_json_schema"] == ADD.schema
    question, model, result = sent[1][1]["contents"]
    assert model["parts"][0] == call
    assert result["parts"][0]["functionResponse"] == {
        "id": "1",
        "name": "add",
        "response": {"output": '{"sum": 2}'},
    }
    assert "tools" not in sent[1][1]


BUSY = (503, {"error": {"code": 503, "message": "High demand.", "status": "UNAVAILABLE"}})
LIMIT = (429, {"error": {"code": 429, "message": "Quota.", "status": "RESOURCE_EXHAUSTED"}})


def test_another_gemini_model_takes_over_when_one_is_unavailable(gemini):
    client, replies, sent = gemini
    call = {
        "functionCall": {"id": "1", "name": "add", "args": {"a": 1}},
        "thoughtSignature": "c2ln",
    }
    # Each model is tried twice.
    replies += [
        reply(call),
        BUSY,
        BUSY,
        LIMIT,
        LIMIT,
        reply({"text": "Two."}),
        reply({"text": "3"}),
    ]

    async def talk():
        conversation = ["How much?"]
        step = await client.next_step("", conversation, [ADD])
        conversation += [step, [ToolResult(step.calls[0], "2")]]
        second = await client.next_step("", conversation, [ADD])
        return second, await client.next_step("", ["Again?"], [])

    second, third = asyncio.run(talk())
    assert (second.text, second.model) == ("Two.", "gemini-3.5-flash-lite")
    models = [path.split("models/")[1].split(":")[0] for path, _ in sent]
    assert models == (
        ["gemini-3.8-flash"] * 3 + ["gemini-3.6-flash"] * 2 + ["gemini-3.5-flash-lite"] * 2
    )
    # The first model's signature would be refused by another one.
    part = sent[5][1]["contents"][1]["parts"][0]
    assert part["functionCall"] == call["functionCall"]
    assert base64.b64decode(part["thoughtSignature"]) == b"skip_thought_signature_validator"
    assert third.text == "3"


def test_every_gemini_model_unavailable_is_explained(gemini):
    client, replies, _ = gemini
    replies += [BUSY] * 6
    with pytest.raises(LLMError, match="overloaded"):
        asyncio.run(client.next_step("", ["Hi"], []))


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        ((400, {"error": {"code": 400, "message": "API key not valid."}}), "did not accept"),
        ((404, {"error": {"code": 404, "message": "x"}}), "no model called gemini-3.8-flash"),
        (reply({"text": "Cut"}, reason="MAX_TOKENS"), "MAX_TOKENS"),
        ((200, {"promptFeedback": {"blockReason": "SAFETY"}}), "declined"),
    ],
)
def test_gemini_problems_are_explained(gemini, answer, message):
    client, replies, _ = gemini
    replies.append(answer)
    with pytest.raises(LLMError, match=message):
        asyncio.run(client.next_step("", ["Hi"], []))


def test_optional_arguments_are_simplified_for_gemini():
    schema = {
        "title": "getArguments",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            # An argument may itself be called title.
            "title": {
                "anyOf": [{"type": "array", "items": {"type": "integer"}}, {"type": "null"}],
                "default": None,
                "description": "Numbers.",
            }
        },
    }
    assert simplify(schema) == {
        "type": "object",
        "properties": {
            "title": {"type": "array", "items": {"type": "integer"}, "description": "Numbers."}
        },
    }


def test_a_missing_key_is_explained():
    settings = Settings(_env_file=None, db_user="x", db_password="y", gemini_api_key="")
    with pytest.raises(LLMError, match="inventory-agent setup"):
        LLMClientFactory.get_client(settings)


def test_the_command_prints_answers_without_bold_marks(server, monkeypatch, capsys):
    settings = Settings(_env_file=None, db_user="x", db_password="y")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    llm = Script("**GROCERY I** sold **5** units.")
    monkeypatch.setattr("inventory_agent.query.build_facade", lambda *_: QueryFacade(llm, server))
    assert cli.main(["ask", "What sold most?"]) == 0
    assert capsys.readouterr().out == "GROCERY I sold 5 units.\n"


def test_setup_changes_only_its_own_lines(tmp_path):
    path = tmp_path / ".env"
    path.write_text("# mine\nINVENTORY_GEMINI_API_KEY=\nINVENTORY_DB_USER=me")
    write_env(path, {"INVENTORY_GEMINI_API_KEY": r"a\1b", "INVENTORY_NEW": "2"})
    assert path.read_text() == (
        "# mine\nINVENTORY_GEMINI_API_KEY=a\\1b\nINVENTORY_DB_USER=me\nINVENTORY_NEW=2\n"
    )
    assert path.stat().st_mode & 0o777 == 0o600
