"""Multi-agent ADK 2.0 workflow for Horse Log Agent.

Graph (``horse_log_workflow``):
    START
      -> intake_agent           (LlmAgent, FAST tier, output_schema=ParsedRiderRequest)
      -> history_analyst_agent  (LlmAgent, BALANCED tier, 3 read-only tools)
      -> route_and_log_node     (@node, deterministic logging + trigger & recurrence gate)
           ├── "info"           -> respond_info_node         (stats, plan, or guided error)
           ├── "logged_ok"      -> confirm_good_session_node (good ride, plan unchanged)
           └── "retro"/DEFAULT  -> retro_coach_agent         (LlmAgent, REASONING tier)
                                     -> request_plan_approval_node (self-eval + HITL RequestInput)
                                     -> finalize_plan_update_node  (fail-closed plan update)
"""

from __future__ import annotations

import hashlib
import os
import re
import uuid
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal

from dotenv import load_dotenv
from google.adk import Context, Event, Runner, Workflow
from google.adk.agents import LlmAgent
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps.app import App, EventsCompactionConfig, ResumabilityConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.events import EventActions, RequestInput
from google.adk.models import Gemini
from google.adk.workflow import DEFAULT_ROUTE, node
from google.genai import types

from .guardrails import build_guardrail_plugins, self_evaluate_retro_proposal
from .memory import build_memory_service, build_session_service, memory_consolidator
from .observability import (
    ObservabilityPlugin,
    bootstrap_runtime_secrets,
    configure_tracing,
    get_logger,
    redact_pii,
    traced_action,
)
from .prompts import (
    COMPACTION_SUMMARY_PROMPT,
    HISTORY_ANALYST_INSTRUCTION,
    INTAKE_INSTRUCTION,
    RETRO_COACH_INSTRUCTION,
)
from .schemas import ParsedRiderRequest, RetroProposal
from .tools import (
    ISSUE_PLAYBOOK,
    KNOWN_HORSES,
    detect_recurring_issues,
    get_training_stats,
    get_weekly_training_plan,
    log_training_session,
    normalize_horse_name,
    update_next_planned_session,
)

load_dotenv(override=False)
bootstrap_runtime_secrets()
logger = get_logger("agent")

OVERLOAD_MINUTES = 90
LOW_RATING_THRESHOLD = 2
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_APPROVE_TOKENS = frozenset({"approve", "approved", "yes", "oui", "valide", "valider", "accept", "ok"})
_REJECT_TOKENS = frozenset({"reject", "rejected", "no", "non", "refuse", "refuser", "deny", "cancel", "annule"})
_NEGATION_TOKENS = frozenset({"not", "pas", "maybe", "peut", "never", "jamais"})

# ---------------------------------------------------------------------------
# Strategic Model Routing (FAST / BALANCED / REASONING)
# ---------------------------------------------------------------------------

TaskKind = Literal["intake", "compaction", "history_analysis", "retro_coaching"]


class ModelTier(StrEnum):
    """Cost/latency/capability tiers mapped to public Gemini model IDs."""

    FAST = "fast"
    BALANCED = "balanced"
    REASONING = "reasoning"


@dataclass(frozen=True)
class ModelRoute:
    """Explainable model-routing decision."""

    tier: ModelTier
    model_name: str
    reason: str


def select_model_for_task(
    task: TaskKind,
    *,
    issue_type: str = "none",
    is_recurring: bool = False,
    rating: int = 4,
) -> ModelRoute:
    """Route each task to the right Gemini tier (overridable via env vars)."""
    fast = os.getenv("MODEL_FAST", "gemini-3.5-flash-lite")
    balanced = os.getenv("MODEL_BALANCED", "gemini-3.8-flash")
    reasoning = os.getenv("MODEL_REASONING", "gemini-3.1-pro-preview")

    if task in {"intake", "compaction"}:
        return ModelRoute(ModelTier.FAST, fast, f"Structured/high-throughput task '{task}' -> FAST.")
    if task == "history_analysis":
        return ModelRoute(ModelTier.BALANCED, balanced, "Read-only tool-calling analysis -> BALANCED.")
    if issue_type in {"health_alert", "none"} or is_recurring or rating <= LOW_RATING_THRESHOLD:
        return ModelRoute(ModelTier.REASONING, reasoning, "High-stakes or recurring retro -> REASONING.")
    return ModelRoute(ModelTier.BALANCED, balanced, "Single moderate-issue retro -> BALANCED.")


# ---------------------------------------------------------------------------
# Pure deterministic helpers (shared with tests & offline eval harness)
# ---------------------------------------------------------------------------


def _text_event(text: str, *, state_delta: dict[str, Any] | None = None) -> Event:
    return Event(
        content=types.Content(role="model", parts=[types.Part.from_text(text=text)]),
        actions=EventActions(state_delta=state_delta) if state_delta else EventActions(),
    )


def parse_human_decision(raw_input: Any) -> tuple[bool, str]:
    """Parse a rider's HITL reply in strict **fail-closed** mode."""
    payload = raw_input
    if isinstance(payload, dict):
        payload = payload.get("decision", payload.get("result", payload.get("response", payload)))
    tokens = set(re.findall(r"[a-z]+", str(payload or "").strip().lower()))
    if tokens & _REJECT_TOKENS or tokens & _NEGATION_TOKENS:
        return False, "REJECTED"
    if tokens & _APPROVE_TOKENS:
        return True, "APPROVED"
    return False, "REJECTED"


def evaluate_rider_request(parsed: dict[str, Any], *, invocation_nonce: str | None = None) -> dict[str, Any]:
    """Deterministically execute stats/plan lookup or log a session + check triggers."""
    intent = str(parsed.get("intent") or "log_session").strip().lower()
    raw_horse = str(parsed.get("horse_name") or "Chiquito").strip()

    if intent == "get_stats":
        stats = get_training_stats(horse_name=raw_horse, limit_sessions=30)
        return {"route": "info", "kind": "stats", "data": stats}

    if intent == "get_plan":
        plan = get_weekly_training_plan(horse_name=raw_horse)
        return {"route": "info", "kind": "plan", "data": plan}

    canonical = normalize_horse_name(raw_horse)
    if canonical is None:
        return {
            "route": "info",
            "kind": "error",
            "data": {
                "status": "error",
                "error_code": "UNKNOWN_HORSE",
                "message": f"Unknown horse '{raw_horse}'. Registered horses: {', '.join(KNOWN_HORSES)}.",
            },
        }

    discipline = str(parsed.get("discipline") or "flatwork").strip().lower()
    duration = max(0, min(300, int(parsed.get("duration_minutes", 45))))
    rating = max(1, min(5, int(parsed.get("rating", 4))))
    intensity = str(parsed.get("intensity") or "moderate").strip().lower()
    issue_type = str(parsed.get("issue_type") or "none").strip().lower()
    raw_date = str(parsed.get("session_date") or "2026-06-15").strip()
    session_date = raw_date if _DATE_RE.match(raw_date) else "2026-06-15"
    rider_contact = str(parsed.get("rider_contact") or "rider@example.com").strip()
    combined_notes = " — ".join(
        part for part in (str(parsed.get("notes") or "").strip(), str(parsed.get("issue_details") or "").strip()) if part
    )
    clean_notes = redact_pii(combined_notes)

    triggers: list[str] = []
    effective_issue = issue_type if issue_type in ISSUE_PLAYBOOK else ("none" if issue_type == "none" else "other")
    if effective_issue != "none":
        triggers.append(f"issue:{effective_issue}")
    if rating <= LOW_RATING_THRESHOLD:
        triggers.append(f"low_rating:{rating}/5")
        if effective_issue == "none":
            effective_issue = "other"
    if duration > OVERLOAD_MINUTES:
        triggers.append(f"overload:{duration}min")
        if effective_issue == "none":
            effective_issue = "fatigue"

    nonce = invocation_nonce or uuid.uuid4().hex[:12]
    idem_seed = f"{canonical}|{session_date}|{discipline}|{duration}|{rating}|{effective_issue}|{nonce}"
    idempotency_key = f"idem_{hashlib.sha256(idem_seed.encode()).hexdigest()[:16]}"

    logged = log_training_session(
        horse_name=canonical,
        discipline=discipline,
        duration_minutes=duration,
        rating=rating,
        intensity=intensity,
        issue_type=effective_issue,
        notes=clean_notes,
        session_date=session_date,
        rider_contact=rider_contact,
        idempotency_key=idempotency_key,
    )
    if logged.get("status") != "ok":
        return {"route": "info", "kind": "error", "data": logged}

    stats = get_training_stats(horse_name=canonical, limit_sessions=30)
    plan = get_weekly_training_plan(horse_name=canonical)

    if not triggers:
        return {
            "route": "logged_ok",
            "horse_name": canonical,
            "rider_ref": logged["rider_ref"],
            "logged": logged,
            "notes_redacted": clean_notes,
            "stats": stats,
            "next_planned_session": plan.get("next_planned_session"),
            "triggers": [],
            "is_recurring": False,
            "idempotency_key": idempotency_key,
        }

    recurrence = detect_recurring_issues(horse_name=canonical, issue_type=effective_issue, lookback_sessions=5)
    is_recurring = bool(recurrence.get("is_recurring", False))
    if is_recurring:
        triggers.append(f"recurring:{effective_issue}({recurrence.get('occurrences', 2)}x)")

    playbook = ISSUE_PLAYBOOK.get(effective_issue, ISSUE_PLAYBOOK["other"])
    model_choice = select_model_for_task(
        "retro_coaching", issue_type=effective_issue, is_recurring=is_recurring, rating=rating
    )
    return {
        "route": "retro",
        "horse_name": canonical,
        "rider_ref": logged["rider_ref"],
        "logged": logged,
        "effective_issue": effective_issue,
        "notes_redacted": clean_notes,
        "triggers": triggers,
        "recurrence": recurrence,
        "is_recurring": is_recurring,
        "playbook": playbook,
        "stats": {
            "total_sessions": stats.get("total_sessions"),
            "total_minutes": stats.get("total_minutes"),
            "average_rating": stats.get("average_rating"),
            "by_discipline": stats.get("by_discipline"),
            "issue_counts": stats.get("issue_counts"),
        },
        "next_planned_session": plan.get("next_planned_session"),
        "selected_retro_model": model_choice.model_name,
        "idempotency_key": idempotency_key,
    }


# ---------------------------------------------------------------------------
# Deterministic ADK Workflow Nodes (@node)
# ---------------------------------------------------------------------------


@node
def route_and_log_node(ctx: Context, node_input: Any) -> Event:
    """Log the session (if applicable) and deterministically pick the next route."""
    del node_input
    parsed = ctx.state.get("parsed_request")
    if not isinstance(parsed, dict):
        parsed = {"intent": "get_stats", "horse_name": "all"}
    inv_id = str(getattr(ctx, "invocation_id", "") or uuid.uuid4().hex[:12])

    with traced_action(
        "workflow.route_and_log_node",
        actor="route_and_log_node",
        intended_args={"intent": parsed.get("intent"), "horse_name": parsed.get("horse_name")},
        rationale="Deterministic session logging and trigger evaluation",
    ) as ts:
        result = evaluate_rider_request(parsed, invocation_nonce=inv_id)
        ts["outcome"] = {"route": result["route"], "triggers": result.get("triggers", [])}

    state_delta: dict[str, Any] = {
        "gate_result": result,
        "app:playbook_version": "2026.1",
        "temp:trigger_evaluated": True,
    }
    if horse := result.get("horse_name"):
        state_delta["user:last_horse"] = horse
    if isinstance(result.get("logged"), dict):
        state_delta["user:last_discipline"] = result["logged"].get("discipline")

    return Event(output=result, actions=EventActions(route=result["route"], state_delta=state_delta))


@node
def respond_info_node(ctx: Context, node_input: dict[str, Any]) -> Event:
    """Format exact stats, weekly training plan, or a guided error message."""
    payload = node_input if isinstance(node_input, dict) else dict(ctx.state.get("gate_result") or {})
    kind = payload.get("kind")
    data = payload.get("data") or {}

    if data.get("status") == "error" or kind == "error":
        opts = data.get("valid_options")
        suffix = f" Valid options: {', '.join(opts)}." if opts else ""
        return _text_event(f"STATUS: ERROR ({data.get('error_code', 'INVALID')}) — {data.get('message', 'Invalid request.')}{suffix}")

    if kind == "plan":
        lines = [f"WEEKLY PLAN — {data['horse_name']} (status: {data['horse_status']})"]
        for row in data.get("weekly_plan", []):
            lines.append(
                f"- {row['day_label']}: {row['discipline']} ({row['duration_minutes']} min) [{row['status']}] — {row['focus']}"
            )
        return _text_event("\n".join(lines))

    disc_str = ", ".join(f"{k}: {v}" for k, v in (data.get("by_discipline") or {}).items()) or "none"
    issue_str = ", ".join(f"{k}: {v}" for k, v in (data.get("issue_counts") or {}).items()) or "none"
    status_str = ", ".join(f"{k}={v}" for k, v in (data.get("horse_status") or {}).items())
    return _text_event(
        f"STATS — {data.get('scope', 'all')} | Status: {status_str}\n"
        f"- Sessions: {data.get('total_sessions', 0)} | Total time: {data.get('total_minutes', 0)} min | "
        f"Avg rating: {data.get('average_rating', 0)}/5\n"
        f"- Disciplines: {disc_str}\n"
        f"- Issues logged: {issue_str}"
    )


@node
def confirm_good_session_node(ctx: Context, node_input: dict[str, Any]) -> Event:
    """Confirm a smooth session (plan unchanged) and consolidate memory async."""
    gate = node_input if isinstance(node_input, dict) else dict(ctx.state.get("gate_result") or {})
    logged = gate["logged"]
    stats = gate["stats"]
    nxt = gate.get("next_planned_session") or {}
    memory_consolidator.schedule(
        horse_name=gate["horse_name"],
        rider_contact=gate["rider_ref"],
        memory_type="session_ok",
        summary=(
            f"{logged['session_id']} {gate['horse_name']}: {logged['discipline']} "
            f"{logged['duration_minutes']} min, rating {logged['rating']}/5. {gate.get('notes_redacted', '')}"
        ),
    )
    next_txt = (
        f"{nxt.get('day_label')}: {nxt.get('discipline')} ({nxt.get('duration_minutes')} min)"
        if nxt
        else "none scheduled"
    )
    return _text_event(
        f"STATUS: LOGGED (plan unchanged) | {logged['session_id']} — {gate['horse_name']}: "
        f"{logged['discipline']} {logged['duration_minutes']} min, {logged['rating']}/5.\n"
        f"Updated stats: {stats['total_sessions']} sessions, {stats['total_minutes']} min total, "
        f"avg {stats['average_rating']}/5.\n"
        f"Next planned session: {next_txt}.",
        state_delta={"last_session_id": logged["session_id"], "last_decision": "LOGGED_OK"},
    )


@node
def request_plan_approval_node(ctx: Context, node_input: Any) -> RequestInput:
    """Run vet-safety self-eval and pause for HITL Before -> After confirmation."""
    gate = dict(ctx.state.get("gate_result") or {})
    raw_prop = node_input if isinstance(node_input, dict) else ctx.state.get("retro_proposal")
    issue = str(gate.get("effective_issue", "other"))
    playbook = gate.get("playbook") or ISSUE_PLAYBOOK.get(issue, ISSUE_PLAYBOOK["other"])
    checked = self_evaluate_retro_proposal(
        raw_prop if isinstance(raw_prop, dict) else None,
        issue_type=issue,
        is_recurring=bool(gate.get("is_recurring", False)),
        playbook=playbook,
    )
    ctx.state["verified_proposal"] = checked

    nxt = gate.get("next_planned_session") or {}
    before = f"{nxt.get('day_label', 'Next')}: {nxt.get('discipline', '?')} ({nxt.get('duration_minutes', 0)} min) — {nxt.get('focus', '')}"
    after = (
        f"ALL UPCOMING SESSIONS -> REST_HOLD (0 min) — {checked['proposed_focus']}"
        if checked["set_rest_hold"]
        else f"{nxt.get('day_label', 'Next')}: {checked['proposed_discipline']} ({checked['proposed_duration_minutes']} min) — {checked['proposed_focus']}"
    )
    pro_note = " | PRO CHECK RECOMMENDED (vet/osteo/saddler/dentist/coach)." if checked["recommend_professional_check"] else ""
    idem = str(gate.get("idempotency_key", uuid.uuid4().hex[:12]))

    logger.info(
        "Pausing for HITL training-plan approval",
        extra={"event_type": "hitl_pause", "horse_name": gate.get("horse_name"), "severity": checked["severity"], "triggers": gate.get("triggers")},
    )
    return RequestInput(
        interrupt_id=f"plan_{idem[-10:]}",
        message=(
            f"RETRO & HITL APPROVAL — {gate.get('horse_name')} "
            f"(session {gate.get('logged', {}).get('session_id')} logged) | "
            f"Severity: {checked['severity']} | Triggers: {', '.join(gate.get('triggers', []))}{pro_note}\n"
            f"Retro: {checked['retro_summary']}\n"
            f"BEFORE: {before}\n"
            f"AFTER:  {after}\n"
            "Reply 'approve' (or 'oui') to apply this plan change, or 'reject' (or 'non') to keep the current plan. "
            "Any ambiguous reply defaults to REJECTED (fail-closed)."
        ),
        payload={"horse_name": gate.get("horse_name"), "before": before, "after": after, "proposal": checked},
    )


@node
def finalize_plan_update_node(ctx: Context, node_input: Any) -> Event:
    """Apply the plan change ONLY on explicit rider approval (fail-closed)."""
    gate = dict(ctx.state.get("gate_result") or {})
    issue = str(gate.get("effective_issue", "other"))
    playbook = gate.get("playbook") or ISSUE_PLAYBOOK.get(issue, ISSUE_PLAYBOOK["other"])
    proposal = ctx.state.get("verified_proposal")
    if not isinstance(proposal, dict):
        proposal = self_evaluate_retro_proposal(
            ctx.state.get("retro_proposal") if isinstance(ctx.state.get("retro_proposal"), dict) else None,
            issue_type=issue,
            is_recurring=bool(gate.get("is_recurring", False)),
            playbook=playbook,
        )

    horse = str(gate.get("horse_name", "Chiquito"))
    approved, decision = parse_human_decision(node_input)

    if approved:
        updated = update_next_planned_session(
            horse_name=horse,
            new_discipline=str(proposal["proposed_discipline"]),
            new_duration_minutes=int(proposal["proposed_duration_minutes"]),
            new_focus=str(proposal["proposed_focus"]),
            reason=f"Triggers: {', '.join(gate.get('triggers', []))}",
            set_rest_hold=bool(proposal["set_rest_hold"]),
            human_approved=True,
        )
        msg = (
            f"STATUS: PLAN UPDATED ({updated.get('horse_status', 'ACTIVE')}) for {horse}.\n"
            f"BEFORE: {updated.get('previous_session')}\n"
            f"AFTER:  {updated.get('updated_session')}"
        )
    else:
        msg = (
            f"STATUS: PLAN UNCHANGED (REJECTED / fail-closed) for {horse}. "
            f"Your session {gate.get('logged', {}).get('session_id', '')} stays logged, "
            "and the existing training plan was NOT modified."
        )

    memory_consolidator.schedule(
        horse_name=horse,
        rider_contact=str(gate.get("rider_ref", "demo-rider")),
        memory_type="retro_decision",
        summary=(
            f"{horse} issue={issue} triggers={gate.get('triggers', [])} "
            f"severity={proposal['severity']} -> HITL {decision}; "
            f"proposed={proposal['proposed_discipline']} ({proposal['proposed_duration_minutes']} min)"
        ),
    )
    return _text_event(msg, state_delta={"last_decision": decision})


# ---------------------------------------------------------------------------
# Multi-Agent Workflow, App & Persistent Runner Factory
# ---------------------------------------------------------------------------


def build_app() -> tuple[Workflow, App]:
    """Build the Horse Log ADK 2.0 multi-agent workflow and configured App."""
    intake_route = select_model_for_task("intake")
    analyst_route = select_model_for_task("history_analysis")
    retro_route = select_model_for_task("retro_coaching")
    compaction_route = select_model_for_task("compaction")

    intake_agent = LlmAgent(
        name="intake_agent",
        description="Parses a French or English rider message into ParsedRiderRequest.",
        model=intake_route.model_name,
        instruction=INTAKE_INSTRUCTION,
        output_schema=ParsedRiderRequest,
        output_key="parsed_request",
        include_contents="none",
        generate_content_config=types.GenerateContentConfig(temperature=0.0),
    )

    history_analyst_agent = LlmAgent(
        name="history_analyst_agent",
        description="Fetches exact training stats, weekly plan, and recurring issues (read-only).",
        model=analyst_route.model_name,
        instruction=HISTORY_ANALYST_INSTRUCTION,
        tools=[get_training_stats, get_weekly_training_plan, detect_recurring_issues],
        output_key="history_brief",
        include_contents="none",
        generate_content_config=types.GenerateContentConfig(temperature=0.1),
    )

    retro_coach_agent = LlmAgent(
        name="retro_coach_agent",
        description="Produces a grounded retrospective and ad-hoc next-session adaptation proposal.",
        model=retro_route.model_name,
        instruction=RETRO_COACH_INSTRUCTION,
        output_schema=RetroProposal,
        output_key="retro_proposal",
        include_contents="none",
        generate_content_config=types.GenerateContentConfig(temperature=0.2),
    )

    workflow = Workflow(
        name="horse_log_workflow",
        description="Adaptive equestrian training log with stats, trigger-based retro, and HITL plan updates.",
        edges=[
            ("START", intake_agent, history_analyst_agent, route_and_log_node),
            (
                route_and_log_node,
                {
                    "info": respond_info_node,
                    "logged_ok": confirm_good_session_node,
                    "retro": retro_coach_agent,
                    DEFAULT_ROUTE: retro_coach_agent,
                },
            ),
            (retro_coach_agent, request_plan_approval_node, finalize_plan_update_node),
        ],
    )

    compaction = EventsCompactionConfig(
        summarizer=LlmEventSummarizer(
            llm=Gemini(model=compaction_route.model_name),
            prompt_template=COMPACTION_SUMMARY_PROMPT,
        ),
        compaction_interval=int(os.getenv("COMPACTION_INTERVAL", "4")),
        overlap_size=int(os.getenv("COMPACTION_OVERLAP_SIZE", "1")),
        token_threshold=int(os.getenv("COMPACTION_TOKEN_THRESHOLD", "12000")),
        event_retention_size=int(os.getenv("COMPACTION_EVENT_RETENTION", "6")),
    )

    enable_cache = os.getenv("ENABLE_CONTEXT_CACHE", "true").strip().lower() in {"1", "true", "yes"}
    cache_cfg = (
        ContextCacheConfig(
            min_tokens=4_096,
            ttl_seconds=1_800,
            cache_intervals=10,
            create_http_options=types.HttpOptions(timeout=5_000),
        )
        if enable_cache
        else None
    )

    adk_app = App(
        name="app",
        root_agent=workflow,
        plugins=[*build_guardrail_plugins(), ObservabilityPlugin()],
        events_compaction_config=compaction,
        context_cache_config=cache_cfg,
        resumability_config=ResumabilityConfig(is_resumable=True),
    )
    return workflow, adk_app


root_agent, app = build_app()


def create_runner() -> Runner:
    """Create a production ADK Runner wired to persistent sessions and memory."""
    bootstrap_runtime_secrets()
    configure_tracing()
    return Runner(
        app=app,
        session_service=build_session_service(),
        memory_service=build_memory_service(),
        auto_create_session=True,
    )
