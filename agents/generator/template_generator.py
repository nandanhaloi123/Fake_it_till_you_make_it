import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator

FloatArray = NDArray[np.float64]


class Inputs(BaseModel):
    n: int = Field(strict=True)
    seed: int = Field(strict=True)


class Outputs(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    total: FloatArray

    @field_validator("total", mode="before")
    @classmethod
    def as_float_array(cls, value: object) -> FloatArray:
        array = np.asarray(value, dtype=np.float64)
        if array.ndim != 3 or array.shape[1:] != (100, 2) or not np.all(np.isfinite(array)):
            raise ValueError("total must contain finite samples with shape (n, 100, 2)")
        return array


def run(inputs: Inputs) -> Outputs:
    # Agent-generated implementation goes here.
    raise NotImplementedError("Provide the generator implementation")
