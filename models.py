from typing import List

from pydantic import BaseModel


class ReviewRequest(BaseModel):
    filename: str


class ReviewResponse(BaseModel):
    summary: str
    improvements: List[str]
    potential_bugs: List[str]
    documentation_feedback: List[str]
    readability_score: float
