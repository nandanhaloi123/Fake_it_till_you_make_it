"""One model turn, invoked by Dealer using docker exec and a JSON stdin/stdout."""

import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

from openai import OpenAI


def run_turn(request: dict, workspace: Path = Path("/work")) -> dict:
    role = request["role"]
    if role not in ("generator", "discriminator"):
        raise ValueError("Unknown agent role")
    history = (workspace / request["history_dir"]).resolve()
    if not history.is_relative_to(workspace.resolve()):
        raise ValueError("History must belong to this agent's workspace")
    sys.path.insert(0, str(workspace))
    tool_module = importlib.import_module(f"tool_{role}")
    schema = getattr(tool_module, f"{role.upper()}_TOOL")
    tool = {"type": "function", "function": {key: value for key, value in schema.items() if key != "type"}}
    packages = sorted(f"{item.metadata['Name']}=={item.version}" for item in importlib.metadata.distributions())
    own_files = {path.name: path.read_text() for path in sorted(history.glob("*.py"))}
    metadata = json.loads((history / "metadata.json").read_text())
    client = OpenAI(
        api_key=os.getenv("OPENLLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENLLM_BASE_URL") or os.getenv("OPENAI_BASE_URL")
        or "https://openllm.scilifelab.se/api",
        timeout=request["api_timeout"], max_retries=0,
    )
    model = os.getenv("OPENLLM_MODEL") or os.getenv("OPENAI_MODEL")
    if not model:
        available = client.models.list().data
        if not available:
            raise RuntimeError("The configured API exposes no models")
        model = available[0].id
    system = (
        f"You are the {role} agent in an adversarial simulation. "
        "Your only action is to submit a Python implementation through your custom tool. "
        "Return one tool call plus a short rationale. Your submitted code runs offline "
        "in a fresh container; no network, package installation, training files, "
        "opponent code, environment secrets or persistent state are available. "
        "Use only the Python standard library and installed packages listed below. "
        "Each sample contains 100 pairs of coordinates from a 2D distribution. "
        "G returns shape (n, 100, 2), where n is the number of whole samples; "
        "D receives shape (n, 100, 2) and returns shape (n,), one probability "
        "that each whole 100-point sample is fake. Do not classify individual points. "
        "Lower objective_loss is better. Scores from different opponent revisions "
        "are not directly comparable. Learn from your own code and scalar feedback. "
        "Keep code deterministic for a generator seed and for discriminator inputs. "
        "Installed packages: " + ", ".join(packages)
    )
    reply = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps({
                "request": request, "metadata": metadata, "own_implementations": own_files,
            })},
        ],
        tools=[tool],
        tool_choice={"type": "function", "function": {"name": schema["name"]}},
    )
    message = reply.choices[0].message
    calls = message.tool_calls or []
    if len(calls) != 1 or calls[0].function.name != schema["name"]:
        raise ValueError("Agent must call its own submission tool exactly once")
    return {
        "tool_name": calls[0].function.name,
        "arguments": calls[0].function.arguments,
        "rationale": message.content or "",
    }


def main():
    print(json.dumps(run_turn(json.load(sys.stdin))))


if __name__ == "__main__":
    main()
