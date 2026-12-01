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
        return np.asarray(value, dtype=np.float64)


def run(inputs: Inputs) -> Outputs:
    # Agent-generated implementation goes here.
    raise NotImplementedError("Provide the generator implementation")
