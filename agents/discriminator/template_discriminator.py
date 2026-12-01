import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, field_validator

FloatArray = NDArray[np.float64]


class Inputs(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    values: FloatArray

    @field_validator("values", mode="before")
    @classmethod
    def as_float_array(cls, value: object) -> FloatArray:
        array = np.asarray(value, dtype=np.float64)
        if array.ndim != 3 or array.shape[1:] != (100, 2) or not np.all(np.isfinite(array)):
            raise ValueError("values must contain finite samples with shape (n, 100, 2)")
        return array


class Outputs(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    total: FloatArray

    @field_validator("total", mode="before")
    @classmethod
    def validate_probabilities(cls, value: object) -> FloatArray:
        array = np.asarray(value, dtype=np.float64)
        if not np.all(np.isfinite(array) & (array >= 0) & (array <= 1)):
            raise ValueError("Output values must be finite floats between 0 and 1")
        return array


def _discriminate(values: FloatArray) -> FloatArray:
    """Return one probability of being fake per 100-point sample, shape (n,)."""
    # Agent-generated implementation goes here.
    raise NotImplementedError("Provide the discriminator implementation")


def run(inputs: Inputs) -> Outputs:
    """Validate the discriminator's output range and shape."""
    outputs = Outputs(total=_discriminate(inputs.values))
    expected_shape = (inputs.values.shape[0],)
    if outputs.total.shape != expected_shape:
        raise ValueError(
            f"Output shape {outputs.total.shape} must match "
            f"one probability per sample: {expected_shape}"
        )
    return outputs
