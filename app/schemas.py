"""Strict Pydantic v2 schemas (JSON Schemas) for Horse Log Agent.

Every tool contract uses ``extra="forbid"`` and explicit field descriptions and
bounds so both LLM structured outputs and tool arguments are strictly validated.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

UserIntent = Literal["log_session", "get_stats", "get_plan"]

Discipline = Literal[
    "flatwork",
    "dressage",
    "jumping",
    "polework",
    "lunging",
    "hacking",
    "groundwork",
    "rest",
]

Intensity = Literal["low", "moderate", "high"]

IssueType = Literal[
    "none",
    "stiffness",
    "refusal_or_rushing",
    "tension_or_spookiness",
    "fatigue",
    "health_alert",
    "other",
]

Severity = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


class ParsedRiderRequest(BaseModel):
    """Structured interpretation of a rider's natural-language message (FR or EN)."""

    intent: UserIntent = Field(
        default="log_session",
        description="Whether the rider wants to log a session, view stats, or view the weekly plan.",
    )
    horse_name: str = Field(
        default="Chiquito",
        min_length=1,
        max_length=60,
        description="Horse name (Alkhaline, Chiquito, Cerise, Jad'Or), or 'all' for global stats.",
    )
    discipline: Discipline = Field(
        default="flatwork",
        description="Training discipline: flatwork, dressage, jumping, polework, lunging, hacking, groundwork, or rest.",
    )
    duration_minutes: int = Field(
        default=45,
        ge=0,
        le=300,
        description="Session duration in minutes (0 for a rest day).",
    )
    rating: int = Field(
        default=4,
        ge=1,
        le=5,
        description="Rider's feeling/quality score from 1 (very bad) to 5 (great).",
    )
    intensity: Intensity = Field(
        default="moderate",
        description="Effort level: low, moderate, or high.",
    )
    issue_type: IssueType = Field(
        default="none",
        description=(
            "Primary problem observed: none, stiffness, refusal_or_rushing, "
            "tension_or_spookiness, fatigue, health_alert (lameness, pain, fall, "
            "fever, swelling, cough), or other."
        ),
    )
    issue_details: str = Field(
        default="",
        max_length=400,
        description="Short factual summary of the issue observed, if any.",
    )
    notes: str = Field(
        default="",
        max_length=600,
        description="Short session note without raw emails or phone numbers.",
    )
    session_date: str = Field(
        default="2026-06-15",
        description="Session date in YYYY-MM-DD format.",
    )
    rider_contact: str = Field(
        default="rider@example.com",
        max_length=160,
        description="Optional rider email/identifier (pseudonymized before storage).",
    )
    days_window: int = Field(
        default=30,
        ge=1,
        le=365,
        description="Lookback window in days when intent is get_stats.",
    )


class RetroProposal(BaseModel):
    """Structured retrospective and ad-hoc next-session adjustment proposal."""

    severity: Severity = Field(..., description="Issue severity: LOW, MEDIUM, HIGH, or CRITICAL.")
    retro_summary: str = Field(
        ...,
        min_length=10,
        max_length=600,
        description="Concise retrospective grounded in the logged session and recent history.",
    )
    proposed_discipline: Discipline = Field(
        ...,
        description="Suggested discipline for the next planned session (must be 'rest' on health_alert).",
    )
    proposed_duration_minutes: int = Field(
        ...,
        ge=0,
        le=120,
        description="Suggested duration in minutes (must be 0 on health_alert).",
    )
    proposed_focus: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="Concrete ad-hoc exercise or rest/professional-check recommendation (no vet diagnosis).",
    )
    set_rest_hold: bool = Field(
        default=False,
        description="True to freeze the horse's training plan in REST_HOLD (required for health_alert).",
    )
    recommend_professional_check: bool = Field(
        default=False,
        description="True when a vet, osteopath, saddler, dentist, farrier, or coach should check the horse.",
    )
    confidence: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="Self-evaluated confidence score between 0.0 and 1.0.",
    )


class LogSessionInput(BaseModel):
    """Strict input schema for ``log_training_session``."""

    model_config = ConfigDict(extra="forbid")

    horse_name: str = Field(..., min_length=1, max_length=60)
    discipline: Discipline
    duration_minutes: int = Field(..., ge=0, le=300)
    rating: int = Field(..., ge=1, le=5)
    intensity: Intensity = "moderate"
    issue_type: IssueType = "none"
    notes: str = Field(default="", max_length=600)
    session_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    rider_contact: str = Field(default="rider@example.com", max_length=160)
    idempotency_key: str | None = Field(default=None, max_length=128)


class LogSessionOutput(BaseModel):
    """Strict output schema for ``log_training_session``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    session_id: str
    horse_name: str
    rider_ref: str
    discipline: Discipline
    duration_minutes: int
    rating: int
    issue_type: IssueType
    idempotent_replay: bool = False


class StatsQueryInput(BaseModel):
    """Strict input schema for ``get_training_stats``."""

    model_config = ConfigDict(extra="forbid")

    horse_name: str = Field(default="all", min_length=1, max_length=60)
    limit_sessions: int = Field(default=30, ge=1, le=200)


class PlanQueryInput(BaseModel):
    """Strict input schema for ``get_weekly_training_plan``."""

    model_config = ConfigDict(extra="forbid")

    horse_name: str = Field(..., min_length=1, max_length=60)


class RecurringIssueInput(BaseModel):
    """Strict input schema for ``detect_recurring_issues``."""

    model_config = ConfigDict(extra="forbid")

    horse_name: str = Field(..., min_length=1, max_length=60)
    issue_type: IssueType
    lookback_sessions: int = Field(default=5, ge=1, le=30)


class UpdatePlanInput(BaseModel):
    """Strict input schema for ``update_next_planned_session``."""

    model_config = ConfigDict(extra="forbid")

    horse_name: str = Field(..., min_length=1, max_length=60)
    new_discipline: Discipline
    new_duration_minutes: int = Field(..., ge=0, le=180)
    new_focus: str = Field(..., min_length=3, max_length=500)
    reason: str = Field(..., min_length=3, max_length=400)
    set_rest_hold: bool = False
    human_approved: bool = Field(
        default=False,
        description="Must be True; training plans are never modified without explicit HITL approval.",
    )


class UpdatePlanOutput(BaseModel):
    """Strict output schema for ``update_next_planned_session``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    horse_name: str
    day_label: str
    previous_session: str
    updated_session: str
    horse_status: Literal["ACTIVE", "REST_HOLD"]


class ToolErrorResponse(BaseModel):
    """Guided error payload telling the LLM how to recover instead of crashing."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["error"] = "error"
    error_code: str
    message: str
    recovery_instruction: str
    retryable: bool = False
    valid_options: list[str] = Field(default_factory=list)


def export_json_schemas() -> dict[str, dict[str, Any]]:
    """Export Draft 2020-12 JSON Schemas for all LLM and tool contracts."""
    models: tuple[type[BaseModel], ...] = (
        ParsedRiderRequest,
        RetroProposal,
        LogSessionInput,
        LogSessionOutput,
        StatsQueryInput,
        PlanQueryInput,
        RecurringIssueInput,
        UpdatePlanInput,
        UpdatePlanOutput,
        ToolErrorResponse,
    )
    return {m.__name__: m.model_json_schema() for m in models}
