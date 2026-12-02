from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field


class Detection(BaseModel):
    bbox: Annotated[list[float], Field(min_length=4, max_length=4)]  # [x, y, w, h] en píxeles
    score: float = Field(ge=0, le=1)
    label: Optional[str] = None  # solo en modo c


class PredictResponse(BaseModel):
    verdict: Literal["OK", "DEFECTO"]
    confidence: float = Field(ge=0, le=1)
    mode: Literal["a", "b", "c"]
    detections: Optional[list[Detection]] = None  # solo modos b y c
    image_size: Annotated[list[int], Field(min_length=2, max_length=2)]
    inference_ms: float