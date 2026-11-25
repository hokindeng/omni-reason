"""Binary decisions, with evidence insufficiency represented separately."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from videoeval.models import Evidence


class CoreEvaluation(BaseModel):
    state: Literal["judged", "insufficient_evidence"]
    verdict: Literal["Pass", "Fail"] | None
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(min_length=1)
    evidence: list[Evidence]

    @model_validator(mode="after")
    def consistent_decision(self):
        if (self.state == "judged") != (self.verdict is not None):
            raise ValueError("judged requires Pass/Fail; insufficient_evidence requires null")
        return self
