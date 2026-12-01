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
    if role=="discriminator":
        system += "Here is a sample of 100 real values for you to get started: "
        "101	-1.6582	0.8912"
        "101	-0.0580	-0.5999"
        "101	-0.2508	1.0368"
        "101	0.7312	-0.1279"
        "101	-1.1391	-1.0685"
        "101	0.7530	-1.2777"
        "101	-0.1182	2.6811"
        "101	0.4596	0.7422"
        "101	-1.0610	-1.2273"
        "101	0.7958	-0.2824"
        "101	1.1736	0.1431"
        "101	3.5564	-0.4723"
        "101	0.3891	-0.7941"
        "101	1.1321	0.5405"
        "101	-0.8612	-0.2173"
        "101	1.4718	1.3517"
        "101	-1.3144	-0.3660"
        "101	1.9214	-0.0672"
        "101	0.2834	1.1269"
        "101	-1.2322	-0.8397"
        "101	-0.2237	1.3046"
        "101	1.1198	0.8198"
        "101	-0.0392	1.2296"
        "101	-0.0526	0.6780"
        "101	1.0120	1.7968"
        "101	0.0437	-0.2626"
        "101	1.3951	1.4719"
        "101	-0.4434	-1.0050"
        "101	1.3190	-1.5417"
        "101	-1.5928	-0.1683"
        "101	0.1024	-1.0600"
        "101	0.2219	0.2665"
        "101	-0.4804	2.0335"
        "101	0.4298	1.1285"
        "101	-1.4562	-1.4648"
        "101	0.4601	1.8549"
        "101	-1.0099	0.1434"
        "101	-1.2351	-0.7186"
        "101	0.1931	-0.4926"
        "101	-1.3055	-1.3279"
        "101	-1.8860	0.4766"
        "101	0.5976	0.5926"
        "101	-0.9092	1.0060"
        "101	0.7068	0.0073"
        "101	-0.1568	-0.6491"
        "101	0.1922	1.6172"
        "101	1.1379	-0.2562"
        "101	0.5386	-1.1014"
        "101	0.7301	-0.8309"
        "101	0.6903	2.9691"
        "101	-0.5700	2.9228"
        "101	0.4906	-0.7496"
        "101	-0.7955	2.3650"
        "101	0.4930	-0.5662"
        "101	-0.2035	0.4308"
        "101	-0.0087	0.3459"
        "101	1.7736	-1.1280"
        "101	0.6446	-0.0729"
        "101	-0.4990	1.0722"
        "101	-1.4614	-2.3664"
        "101	0.2245	-0.1382"
        "101	-1.3528	-1.7106"
        "101	1.9306	0.4630"
        "101	0.0196	2.1952"
        "101	1.0221	1.7693"
        "101	-1.1800	-1.2174"
        "101	0.6171	0.4145"
        "101	1.2497	-1.6308"
        "101	0.7036	0.9893"
        "101	0.9362	-0.4067"
        "101	0.5186	-0.7757"
        "101	-0.2929	-1.0429"
        "101	-0.7587	-0.2410"
        "101	-0.4909	-0.7588"
        "101	-1.2996	1.9611"
        "101	-0.5006	0.3300"
        "101	-1.7590	1.3576"
        "101	0.1672	-0.4439"
        "101	-0.4351	0.8694"
        "101	-2.9531	-0.8242"
        "101	-0.1191	-0.1306"
        "101	2.5053	-0.3376"
        "101	0.9902	1.8117"
        "101	0.6706	-0.6738"
        "101	-1.2845	0.7454"
        "101	1.6450	0.5460"
        "101	1.2334	2.5919"
        "101	0.8374	-1.1006"
        "101	0.0511	1.3702"
        "101	-0.2488	1.5057"
        "101	-0.0669	0.3343"
        "101	-0.3507	0.1595"
        "101	0.2124	-1.6085"
        "101	-0.4416	-1.2332"
        "101	-0.4071	-0.7952"
        "101	1.0118	1.0234"
        "101	0.5603	-1.2676"
        "101	-0.0981	-1.3472"
        "101	-0.1473	0.6474"
        "101	0.9921	0.4728"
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
