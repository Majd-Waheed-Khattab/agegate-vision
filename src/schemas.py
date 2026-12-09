from enum import Enum
from typing import List, Tuple
from pydantic import BaseModel, Field


class PrivacyMode(str, Enum):
    NONE = "none"
    MINORS_ONLY = "minors_only"
    ALL_FACES = "all_faces"


class AgeStatus(str, Enum):
    MINOR = "MINOR"
    CHECK = "CHECK"
    ADULT = "ADULT"


class FaceResult(BaseModel):
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    estimated_age: int
    gender: str
    status: AgeStatus
    det_score: float = Field(ge=0.0, le=1.0)


class AnalysisResponse(BaseModel):
    total_faces: int
    minors_count: int
    check_count: int
    adults_count: int
    latency_ms: float
    privacy_mode: PrivacyMode
    faces: List[FaceResult]
