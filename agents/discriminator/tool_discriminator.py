"""Register DISCRIMINATOR_TOOL only with the discriminator agent."""

from pathlib import Path

from pydantic import ValidationError

from agent_support.submission_tool import Implementation, RuntimeValidator, Submission, submit_python


DISCRIMINATOR_TOOL = {
    "type": "function",
    "name": "submit_discriminator",
    "description": (
        "Create and validate a discriminator Python file from a fixed template. "
        "Submit only the body of _discriminate(values, train_values, train_labels), "
        "without a function declaration or Markdown. values is a NumPy float array of shape "
        "(n, 100, 2), containing n unlabelled samples of 100 coordinate pairs each. "
        "train_values (m, 100, 2) with train_labels (m,), 0 = real and 1 = fake from the "
        "current generator, is a labelled training set you may fit on inside the function. "
        "NumPy is available as np. Return a NumPy float array of "
        "shape (n,), one finite probability of being fake in [0, 1] per "
        "whole 100-point sample, not per coordinate pair. "
        "The template wraps the result in Outputs and validates it. "
        "Use only Python's standard library and packages already installed."
    ),
    "strict": True,
    "parameters": Implementation.model_json_schema(),
}


def submit_discriminator(
    arguments: str, output_dir: str | Path = "generated/discriminators", *,
    validator: RuntimeValidator | None = None,
    filename: str | None = None,
) -> dict:
    """Handle discriminator tool-call arguments; the agent cannot select a kind."""
    try:
        implementation = Implementation.model_validate_json(arguments)
    except ValidationError as error:
        return {"ok": False, "error": str(error)}
    submission = Submission(kind="discriminator", body=implementation.body)
    return submit_python(
        submission.model_dump_json(), output_dir,
        template_dir=Path(__file__).parent, validator=validator, filename=filename,
    )
