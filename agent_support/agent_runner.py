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
    metadata = json.loads((history / "metadata.json").read_text())
    # Keep the prompt bounded: the current implementation plus the last few candidates.
    paths = sorted(history.glob("*.py"))
    current = (metadata.get("implementations") or {}).get(metadata.get("current") or "", {}).get("file")
    keep = {path.name for path in paths[-6:]} | ({current} if current else set())
    own_files = {path.name: path.read_text() for path in paths if path.name in keep}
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
        "Each turn, submit a CHANGED implementation that you expect to lower your objective_loss "
        "relative to the current one (metadata.current); resubmitting identical code is rejected. "
        "Read the 'feedback' in your evaluations and the decision_reason of rejected attempts. "
        "Installed packages: " + ", ".join(packages)
    )
    # Earlier versions appended a hard-coded real sample here, but the continuation lines were
    # separate string statements, so nothing reached the prompt. D now receives labelled
    # training data at run time instead (inside the sandbox), so the agent never sees raw data.
    if role == "discriminator":
        system += (
            " Your function receives a labelled training set (train_values, train_labels; "
            "0 = real, 1 = fake from the current generator) and may fit any model on it at "
            "run time. Each evaluation's 'feedback' reports accuracy on real and fake test "
            "samples, mean P(fake) per class and the number of confident errors."
        )
    else:
        system += (
            " Each evaluation's 'feedback.own_fakes' lists, per dataset, the generator_seed and n "
            "used to draw your test fakes, how many D caught, and the indices of your most- and "
            "least-caught samples. Call your own code with that n and seed to inspect them."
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
