"""Register GENERATOR_TOOL only with the generator agent."""

from pathlib import Path

from pydantic import ValidationError

from agent_support.submission_tool import Implementation, RuntimeValidator, Submission, submit_python


GENERATOR_TOOL = {
    "type": "function",
    "name": "submit_generator",
    "description": (
        "Create and validate a generator Python file from a fixed template. "
        "Submit only the body of run(inputs), without a function declaration "
        "or Markdown. inputs.n and inputs.seed are integers. NumPy is available "
        "as np. Return Outputs(total=array), where array is a finite NumPy "
        "float array of shape (inputs.n, 100, 2). inputs.n counts whole "
        "samples; each sample contains 100 coordinate pairs from a 2D distribution. "
        "Use only Python's standard library and packages already installed."
    ),
    "strict": True,
    "parameters": Implementation.model_json_schema(),
}


def submit_generator(
    arguments: str, output_dir: str | Path = "generated/generators", *,
    validator: RuntimeValidator | None = None,
    filename: str | None = None,
) -> dict:
    """Handle generator tool-call arguments; the agent cannot select a kind."""
    try:
        implementation = Implementation.model_validate_json(arguments)
    except ValidationError as error:
        return {"ok": False, "error": str(error)}
    submission = Submission(kind="generator", body=implementation.body)
    return submit_python(
        submission.model_dump_json(), output_dir,
        template_dir=Path(__file__).parent, validator=validator, filename=filename,
    )
