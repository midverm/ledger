import json
from datetime import date, datetime, timezone
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
FactText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Timestamp = datetime | date
Relation = Literal["NEW", "DUPLICATE", "UPDATES", "CORRECTS", "EXTENDS", "CONTRADICTS", "UNRELATED"]


def timestamp(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = (
            datetime.fromisoformat(value)
            if "T" in value or " " in value
            else date.fromisoformat(value)
        )
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ValueError("Timestamps must include a timezone")
        return value.astimezone(timezone.utc).isoformat()
    return datetime(value.year, value.month, value.day, tzinfo=timezone.utc).isoformat()


class InputModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TimeFields(InputModel):
    valid_from: Timestamp | None = None
    valid_to: Timestamp | None = None
    event_at: Timestamp | None = None
    expires_at: Timestamp | None = None

    @field_validator("valid_from", "valid_to", "event_at", "expires_at", mode="before")
    @classmethod
    def aware(cls, value):
        return timestamp(value)

    @model_validator(mode="after")
    def ordered(self):
        if (
            self.valid_from
            and self.valid_to
            and timestamp(self.valid_from) >= timestamp(self.valid_to)
        ):
            raise ValueError("valid_to must follow valid_from (exclusive end)")
        return self


class TurnRequest(InputModel):
    user_id: Identifier
    session_id: Identifier
    client_turn_id: Identifier | None = None
    user_message: str = Field(min_length=1, max_length=100_000)
    assistant_message: str = Field(min_length=1, max_length=100_000)
    source_at: Timestamp | None = None

    @field_validator("source_at", mode="before")
    @classmethod
    def source_time(cls, value):
        return timestamp(value)

    @field_validator("user_message", "assistant_message")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("Message must contain text")
        return value


class MemoryFact(TimeFields):
    fact: FactText
    kind: Literal["static", "dynamic"]
    subject: Identifier
    attribute: Identifier
    evidence: FactText
    change_intent: Literal["new", "transition", "correction"] = "new"
    time_evidence: dict[Literal["valid_from", "valid_to", "event_at", "expires_at"], FactText] = (
        Field(default_factory=dict)
    )
    is_current: bool = True
    confidence: float | None = Field(default=None, ge=0, le=1)


class Extraction(InputModel):
    memories: list[MemoryFact] = Field(max_length=30)


class Relationship(InputModel):
    memory_id: int = Field(strict=True)
    relation: Relation
    evidence: str | None = Field(default=None, max_length=2000)
    transition_at: Timestamp | None = None

    @field_validator("transition_at", mode="before")
    @classmethod
    def transition_time(cls, value):
        return timestamp(value)


class Comparison(InputModel):
    relationships: list[Relationship] = Field(max_length=100)


class QueryPlan(InputModel):
    subject: Identifier | None = None
    attribute: Identifier | None = None
    mode: Literal["current", "history", "at_time", "event", "general", "audit"] = "general"
    terms: list[Identifier] = Field(default_factory=list, max_length=20)
    time_from: Timestamp | None = None
    time_to: Timestamp | None = None
    known_at: Timestamp | None = None
    reference: Identifier | None = None
    reference_relation: Literal["before", "after"] | None = None
    include_uncertainty: bool = True

    @field_validator("time_from", "time_to", "known_at", mode="before")
    @classmethod
    def query_time(cls, value):
        return timestamp(value)

    @model_validator(mode="after")
    def valid_plan(self):
        if self.time_from and self.time_to and timestamp(self.time_from) >= timestamp(self.time_to):
            raise ValueError("Query range must have a positive duration")
        if bool(self.reference) != bool(self.reference_relation):
            raise ValueError("Reference and relation must be supplied together")
        if self.mode == "at_time" and self.time_from is None and self.time_to is None:
            raise ValueError("at_time requires a date or range")
        return self


class SearchRequest(InputModel):
    user_id: Identifier
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]
    top_k: int = Field(default=5, ge=1, le=20)
    as_of: Timestamp | None = None
    time_from: Timestamp | None = None
    time_to: Timestamp | None = None
    recorded_as_of: Timestamp | None = None
    include_history: bool | None = None
    include_retracted: bool = False

    @field_validator("as_of", "time_from", "time_to", "recorded_as_of", mode="before")
    @classmethod
    def query_time(cls, value):
        return timestamp(value)

    @model_validator(mode="after")
    def valid_range(self):
        if self.as_of and (self.time_from or self.time_to):
            raise ValueError("Use as_of or a range")
        if self.time_from and self.time_to and timestamp(self.time_from) >= timestamp(self.time_to):
            raise ValueError("time_to must follow time_from")
        return self


class ContextRequest(SearchRequest):
    session_id: Identifier
    max_characters: int = Field(default=12000, ge=1000, le=64000)

    @model_validator(mode="after")
    def fits(self):
        if len(json.dumps(self.query, ensure_ascii=False)) + 700 > self.max_characters:
            raise ValueError("Budget must leave 700 characters beyond the query")
        return self


class MergeDecision(InputModel):
    canonical_id: int = Field(strict=True, gt=0)
    duplicate_id: int = Field(strict=True, gt=0)


class DerivedFact(InputModel):
    fact: FactText
    kind: Literal["static", "dynamic"]
    subject: Identifier
    attribute: Identifier
    supporting_ids: list[Annotated[int, Field(strict=True, gt=0)]] = Field(
        min_length=2, max_length=5
    )
    confidence: float = Field(ge=0, le=1)


class Consolidation(InputModel):
    merges: list[MergeDecision] = Field(default_factory=list, max_length=7)
    derived: list[DerivedFact] = Field(default_factory=list, max_length=3)


class SourceEvidence(InputModel):
    message_id: int = Field(strict=True, gt=0)
    quote: FactText


class ConflictReview(InputModel):
    relation: Literal["UNRESOLVED", "UPDATES", "CORRECTS", "COMPATIBLE"] = "UNRESOLVED"
    winner_id: int | None = Field(default=None, strict=True, gt=0)
    transition_at: Timestamp | None = None
    evidence: list[SourceEvidence] = Field(default_factory=list, max_length=3)

    @field_validator("transition_at", mode="before")
    @classmethod
    def transition_time(cls, value):
        return timestamp(value)


class ProfileSection(InputModel):
    text: str = Field(max_length=1200)
    memory_ids: list[Annotated[int, Field(strict=True, gt=0)]] = Field(max_length=100)
