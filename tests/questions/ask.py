"""Check the query engine against questions with known answers, on the full data.

    python tests/questions/ask.py --tools   calls each tool the right way; needs no AI
    python tests/questions/ask.py           asks the AI every question; uses your API key

Run it from the folder with your `.env`. Run the second form after changing a tool, the prompt or
the AI model.
"""

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

import yaml

from inventory_agent.config import get_settings
from inventory_agent.db import make_engine
from inventory_agent.query import build_facade
from inventory_agent.query.clients.base import ToolCall
from inventory_agent.query.tool_client import ToolClient
from inventory_agent.tools.server import server_from_settings

QUESTIONS = yaml.safe_load(Path(__file__).with_name("questions.yaml").read_text())
SCALES = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6}


def missing(entry: dict, text: str) -> list[str]:
    """What the answer should contain but does not."""
    found = [
        float(number.replace(",", "")) * SCALES.get(scale.lower(), 1)
        for number, scale in re.findall(
            r"(\d[\d,]*(?:\.\d+)?)(?:\s*(thousand|million|k|m)\b)?", text, re.IGNORECASE
        )
    ]
    lost = [
        str(number)
        for number in entry.get("numbers", [])
        if not any(abs(value - number) <= 0.01 * number for value in found)
    ]
    return lost + [w for w in entry.get("words", []) if w.casefold() not in text.casefold()]


async def check_tools(settings) -> int:
    wrong = 0
    async with ToolClient(server_from_settings(settings)) as client:
        for entry in QUESTIONS:
            if entry["tool"] == "describe_data":
                continue  # these are about what the AI says
            arguments = json.loads(json.dumps(entry["arguments"], default=str))
            result = await client.call(ToolCall(entry["tool"], arguments))
            lost = ["no error"] if result.failed else missing(entry, result.text)
            wrong += report(entry, lost, result.text)
    return wrong


async def check_answers(settings, pause: float) -> int:
    wrong = 0
    facade = build_facade(make_engine(settings), settings)
    for entry in QUESTIONS:
        answer = await facade.run(entry["question"])
        used = {use.tool for use in answer.tool_calls} or {"none"}
        lost = missing(entry, answer.text)
        if not used & {entry["tool"], *entry.get("other_tools", [])}:
            lost.append(f"a call to {entry['tool']} (used {', '.join(sorted(used))})")
        wrong += report(entry, lost, answer.text)
        await asyncio.sleep(pause)
    return wrong


def report(entry: dict, lost: list[str], text: str) -> bool:
    print(f"{'WRONG' if lost else 'ok   '} {entry['question']}", flush=True)
    if lost:
        print(f"      missing: {', '.join(lost)}\n      got: {text[:600]}")
    return bool(lost)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools", action="store_true", help="only check the tools, without the AI")
    parser.add_argument("--pause", type=float, default=0, help="seconds between questions")
    options = parser.parse_args()
    if options.tools:
        failed = asyncio.run(check_tools(get_settings()))
    else:
        failed = asyncio.run(check_answers(get_settings(), options.pause))
    print(f"{failed} wrong." if failed else "All right.")
    sys.exit(bool(failed))
