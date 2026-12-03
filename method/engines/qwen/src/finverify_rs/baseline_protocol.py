"""Submit-action validation shared with the published one-call baselines."""
from typing import Annotated, Literal
import json

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ActionControl(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    evidence_status: Literal["none", "partial", "sufficient", "conflicting"]
    missing_information: list[Annotated[str, Field(min_length=1, max_length=300)]] = Field(default_factory=list, max_length=5)
    confidence: Literal["low", "medium", "high"]
    risk_flags: list[Literal["calculation", "conflicting_evidence", "weak_support", "retrieval_gap", "table_alignment"]] = Field(default_factory=list, max_length=5)

    @field_validator("missing_information")
    @classmethod
    def clean_missing(cls, value):
        if any(item != item.strip() for item in value) or len(value) != len(set(value)):
            raise ValueError("missing_information must be clean and unique")
        return value

    @field_validator("risk_flags")
    @classmethod
    def unique_flags(cls, value):
        if len(value) != len(set(value)):
            raise ValueError("risk_flags must be unique")
        return value


class SubmitArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    label: Literal["entailed", "refuted"]
    evidence_ids: list[int] = Field(default_factory=list, max_length=30)
    explanation: str = Field(default="", max_length=4000)


class SubmitAction(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    action: Literal["submit_answer"]
    arguments: SubmitArguments
    control: ActionControl | None = None


def parse_submit(raw, paragraph_count):
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("```") and text.endswith("```"):
            lines = text.splitlines()
            if len(lines) >= 3 and lines[0].strip().lower() in {"```", "```json"}:
                text = "\n".join(lines[1:-1]).strip()
        raw = json.loads(text)
    action = SubmitAction.model_validate(raw)
    answer = action.arguments
    if len(answer.evidence_ids) != len(set(answer.evidence_ids)):
        raise ValueError("evidence_ids must be unique")
    if any(not 0 <= identifier < paragraph_count for identifier in answer.evidence_ids):
        raise ValueError("evidence_id outside report")
    return {"label": answer.label, "reason": answer.explanation,
            "evidence_ids": answer.evidence_ids}
