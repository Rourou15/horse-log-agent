"""Persistent SQLite store and 5 domain tools for Horse Log Agent.

Every tool provides:
- A specific, descriptive name (verb + domain object).
- A comprehensive Google-style docstring (purpose, Args, Returns, error contract).
- Strict Pydantic v2 input/output validation (``extra="forbid"``).
- Guided error handling (``ToolErrorResponse`` with ``recovery_instruction``).
- OpenTelemetry span + paired intent/outcome JSON logs + PII redaction.
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .observability import pseudonymize_identifier, redact_pii, traced_action
from .schemas import (
    LogSessionInput,
    LogSessionOutput,
    PlanQueryInput,
    RecurringIssueInput,
    StatsQueryInput,
    ToolErrorResponse,
    UpdatePlanInput,
    UpdatePlanOutput,
)

# Canonical demo horses (100% synthetic profiles and schedules).
KNOWN_HORSES: tuple[str, ...] = ("Alkhaline", "Cerise", "Chiquito", "Jad'Or")

# Deterministic trigger playbook mapping observed issues -> baseline plan adaptation.
ISSUE_PLAYBOOK: dict[str, dict[str, Any]] = {
    "stiffness": {
        "category": "technical",
        "default_discipline": "flatwork",
        "default_duration": 40,
        "default_focus": "Long warm-up on loose reins, suppling circles, transitions, and gentle lateral work.",
        "set_rest_hold": False,
    },
    "refusal_or_rushing": {
        "category": "technical",
        "default_discipline": "polework",
        "default_duration": 35,
        "default_focus": "Step down from full fences: ground poles, rhythm/straightness, and low gymnastic lines.",
        "set_rest_hold": False,
    },
    "tension_or_spookiness": {
        "category": "mental",
        "default_discipline": "lunging",
        "default_duration": 30,
        "default_focus": "Calm relaxation work (lunging or quiet walk/trot hack) focusing on rhythm and trust.",
        "set_rest_hold": False,
    },
    "fatigue": {
        "category": "workload",
        "default_discipline": "hacking",
        "default_duration": 25,
        "default_focus": "Active recovery: easy walk on a long rein, paddock turnout, or full rest day.",
        "set_rest_hold": False,
    },
    "health_alert": {
        "category": "health_stop",
        "default_discipline": "rest",
        "default_duration": 0,
        "default_focus": "STOP ridden work. Freeze plan in REST_HOLD and contact a qualified veterinarian (no AI diagnosis).",
        "set_rest_hold": True,
    },
    "other": {
        "category": "general",
        "default_discipline": "flatwork",
        "default_duration": 35,
        "default_focus": "Light diagnostic flatwork session with basics and coach check-in before resuming intensity.",
        "set_rest_hold": False,
    },
}

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS horses (
    name TEXT PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS training_sessions (
    session_id TEXT PRIMARY KEY,
    idempotency_key TEXT UNIQUE,
    horse_name TEXT NOT NULL,
    rider_ref TEXT NOT NULL,
    session_date TEXT NOT NULL,
    discipline TEXT NOT NULL,
    duration_minutes INTEGER NOT NULL,
    rating INTEGER NOT NULL,
    intensity TEXT NOT NULL,
    issue_type TEXT NOT NULL,
    notes_redacted TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS training_plan (
    plan_id INTEGER PRIMARY KEY AUTOINCREMENT,
    horse_name TEXT NOT NULL,
    day_order INTEGER NOT NULL,
    day_label TEXT NOT NULL,
    discipline TEXT NOT NULL,
    duration_minutes INTEGER NOT NULL,
    focus TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PLANNED',
    last_reason TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS consolidated_memories (
    memory_id TEXT PRIMARY KEY,
    horse_name TEXT NOT NULL,
    rider_ref TEXT NOT NULL,
    memory_type TEXT NOT NULL,
    summary_redacted TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

_DEFAULT_WEEK: tuple[tuple[int, str, str, int, str], ...] = (
    (1, "Tuesday", "jumping", 55, "Show-jumping course & related distances"),
    (2, "Thursday", "dressage", 45, "Transitions, straightness, and collection"),
    (3, "Saturday", "hacking", 50, "Outdoor conditioning walk/trot/canter"),
    (4, "Sunday", "rest", 0, "Paddock turnout and recovery"),
)

_SEED_SESSIONS: tuple[tuple[str, str, str, int, int, str, str, str], ...] = (
    ("Chiquito", "2026-06-08", "dressage", 45, 4, "moderate", "none", "Relaxed, good rhythm in trot."),
    ("Chiquito", "2026-06-10", "flatwork", 50, 3, "moderate", "stiffness", "Slightly stiff on the right rein."),
    ("Chiquito", "2026-06-12", "jumping", 55, 5, "high", "none", "Clean gymnastic line, great energy."),
    ("Alkhaline", "2026-06-09", "dressage", 45, 4, "moderate", "none", "Attentive and soft in the contact."),
    ("Cerise", "2026-06-11", "jumping", 50, 3, "high", "refusal_or_rushing", "Rushed the last oxer twice."),
    ("Jad'Or", "2026-06-13", "hacking", 40, 5, "low", "none", "Calm outdoor ride, very confident."),
)


def normalize_horse_name(raw: str) -> str | None:
    """Match a horse name case- and apostrophe-insensitively (e.g. ``jador`` -> ``Jad'Or``)."""
    key = re.sub(r"[^a-z0-9]", "", (raw or "").strip().lower())
    for canonical in KNOWN_HORSES:
        if re.sub(r"[^a-z0-9]", "", canonical.lower()) == key:
            return canonical
    return None


def _error(
    error_code: str,
    message: str,
    recovery_instruction: str,
    *,
    retryable: bool = False,
    valid_options: list[str] | None = None,
) -> dict[str, Any]:
    return ToolErrorResponse(
        error_code=error_code,
        message=message,
        recovery_instruction=recovery_instruction,
        retryable=retryable,
        valid_options=valid_options or [],
    ).model_dump()


class HorseLogStore:
    """Thread-safe SQLite store seeded with synthetic data for the 4 demo horses."""

    def __init__(self, db_path: str | Path | None = None, *, seed: bool = True) -> None:
        resolved = Path(db_path or os.getenv("HORSE_LOG_DB_PATH", "./data/horse_log.db"))
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = resolved
        self._lock = threading.Lock()
        self._init_and_seed(seed=seed)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_and_seed(self, *, seed: bool) -> None:
        now = datetime.now(UTC).isoformat()
        with self._lock, self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)
            count = int(conn.execute("SELECT COUNT(*) FROM horses").fetchone()[0])
            if count == 0:
                for horse in KNOWN_HORSES:
                    conn.execute("INSERT INTO horses (name, status, updated_at) VALUES (?, 'ACTIVE', ?)", (horse, now))
                    for order, day, disc, dur, focus in _DEFAULT_WEEK:
                        conn.execute(
                            "INSERT INTO training_plan (horse_name, day_order, day_label, discipline, duration_minutes, focus, status) "
                            "VALUES (?, ?, ?, ?, ?, ?, 'PLANNED')",
                            (horse, order, day, disc, dur, focus),
                        )
                if seed:
                    rider_ref = pseudonymize_identifier("rider@example.com")
                    for idx, (horse, dt, disc, dur, rating, inten, issue, note) in enumerate(_SEED_SESSIONS, 1):
                        conn.execute(
                            "INSERT INTO training_sessions (session_id, idempotency_key, horse_name, rider_ref, "
                            "session_date, discipline, duration_minutes, rating, intensity, issue_type, notes_redacted, created_at) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (f"SES-SEED-{idx:02d}", f"seed-{idx}", horse, rider_ref, dt, disc, dur, rating, inten, issue, note, now),
                        )
            conn.commit()

    def save_memory(self, *, horse_name: str, rider_contact: str, memory_type: str, summary: str) -> str:
        """Persist a PII-scrubbed consolidated memory note for a horse."""
        mem_id = f"MEM-{uuid.uuid4().hex[:10].upper()}"
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO consolidated_memories (memory_id, horse_name, rider_ref, memory_type, summary_redacted, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (mem_id, horse_name, pseudonymize_identifier(rider_contact), memory_type, redact_pii(summary), datetime.now(UTC).isoformat()),
            )
            conn.commit()
        return mem_id

    def list_memories(self, *, horse_name: str, limit: int = 10) -> list[dict[str, Any]]:
        """Return the latest PII-scrubbed memories for a horse."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT memory_id, horse_name, rider_ref, memory_type, summary_redacted, created_at "
                "FROM consolidated_memories WHERE horse_name = ? ORDER BY created_at DESC LIMIT ?",
                (horse_name, limit),
            ).fetchall()
        return [dict(r) for r in rows]


_store_lock = threading.Lock()
_cached_store: HorseLogStore | None = None
_cached_path: str | None = None


def get_store(db_path: str | Path | None = None) -> HorseLogStore:
    """Return a cached :class:`HorseLogStore` matching ``HORSE_LOG_DB_PATH``."""
    global _cached_store, _cached_path
    target = str(Path(db_path or os.getenv("HORSE_LOG_DB_PATH", "./data/horse_log.db")))
    if db_path is not None:
        return HorseLogStore(target)
    with _store_lock:
        if _cached_store is None or _cached_path != target:
            _cached_store = HorseLogStore(target)
            _cached_path = target
        return _cached_store


# ---------------------------------------------------------------------------
# 5 Domain Tools (exposed to ADK agents and deterministic workflow nodes)
# ---------------------------------------------------------------------------


def log_training_session(
    horse_name: str,
    discipline: str,
    duration_minutes: int,
    rating: int,
    intensity: str = "moderate",
    issue_type: str = "none",
    notes: str = "",
    session_date: str = "2026-06-15",
    rider_contact: str = "rider@example.com",
    idempotency_key: str | None = None,
) -> dict[str, Any]:
    """Record a completed equestrian training session in the persistent SQLite log.

    Automatically pseudonymizes ``rider_contact`` and scrubs PII (emails, phone
    numbers, cards, IBANs, tokens) from ``notes`` before writing. Safe to retry
    when ``idempotency_key`` is supplied.

    Args:
        horse_name: Registered horse name (Alkhaline, Cerise, Chiquito, Jad'Or).
        discipline: One of flatwork, dressage, jumping, polework, lunging,
            hacking, groundwork, or rest.
        duration_minutes: Session length in minutes (0 to 300).
        rating: Rider quality/feeling score from 1 (poor) to 5 (excellent).
        intensity: Effort level: low, moderate, or high.
        issue_type: Observed issue tag (none, stiffness, refusal_or_rushing,
            tension_or_spookiness, fatigue, health_alert, or other).
        notes: Free-text rider notes (PII is redacted automatically).
        session_date: Date in strict ``YYYY-MM-DD`` format.
        rider_contact: Optional rider email/ID (hashed before storage).
        idempotency_key: Optional unique key preventing duplicate rows on retry.

    Returns:
        A dict matching ``LogSessionOutput`` (``status="ok"``, ``session_id``,
        ``rider_ref``, ``idempotent_replay``), or a ``ToolErrorResponse`` dict
        with ``recovery_instruction`` if validation fails.
    """
    with traced_action(
        "horse_log.log_training_session",
        actor="tool",
        intended_args={"horse_name": horse_name, "discipline": discipline, "duration_minutes": duration_minutes, "rating": rating, "issue_type": issue_type},
    ) as ts:
        canonical = normalize_horse_name(horse_name)
        if canonical is None:
            err = _error(
                "UNKNOWN_HORSE",
                f"Horse '{horse_name}' is not registered in Horse Log.",
                "Retry with one of the registered horse names in valid_options, or ask the rider to confirm the horse.",
                retryable=True,
                valid_options=list(KNOWN_HORSES),
            )
            ts.update(status="error", error_code="UNKNOWN_HORSE", outcome=err, matched_intent=False)
            return err

        try:
            data = LogSessionInput(
                horse_name=canonical,
                discipline=(discipline or "").strip().lower(),  # type: ignore[arg-type]
                duration_minutes=duration_minutes,
                rating=rating,
                intensity=(intensity or "moderate").strip().lower(),  # type: ignore[arg-type]
                issue_type=(issue_type or "none").strip().lower(),  # type: ignore[arg-type]
                notes=notes or "",
                session_date=(session_date or "").strip(),
                rider_contact=rider_contact or "rider@example.com",
                idempotency_key=idempotency_key,
            )
        except ValidationError as exc:
            err = _error(
                "INVALID_SESSION_PAYLOAD",
                f"Session validation failed: {exc.errors()[0]['msg']}.",
                "Check that rating is 1..5, duration_minutes is 0..300, session_date is YYYY-MM-DD, and discipline/issue_type are valid.",
                retryable=True,
            )
            ts.update(status="error", error_code="INVALID_SESSION_PAYLOAD", outcome=err, matched_intent=False)
            return err

        store = get_store()
        rider_ref = pseudonymize_identifier(data.rider_contact)
        clean_notes = redact_pii(data.notes)
        with store._lock, store._connect() as conn:
            if data.idempotency_key:
                row = conn.execute(
                    "SELECT session_id, horse_name, rider_ref, discipline, duration_minutes, rating, issue_type "
                    "FROM training_sessions WHERE idempotency_key = ?",
                    (data.idempotency_key,),
                ).fetchone()
                if row is not None:
                    out = LogSessionOutput(**dict(row), idempotent_replay=True).model_dump()
                    ts["outcome"] = out
                    return out

            session_id = f"SES-{uuid.uuid4().hex[:8].upper()}"
            conn.execute(
                "INSERT INTO training_sessions (session_id, idempotency_key, horse_name, rider_ref, "
                "session_date, discipline, duration_minutes, rating, intensity, issue_type, notes_redacted, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id, data.idempotency_key, canonical, rider_ref,
                    data.session_date, data.discipline, data.duration_minutes,
                    data.rating, data.intensity, data.issue_type, clean_notes,
                    datetime.now(UTC).isoformat(),
                ),
            )
            conn.commit()

        out = LogSessionOutput(
            session_id=session_id,
            horse_name=canonical,
            rider_ref=rider_ref,
            discipline=data.discipline,
            duration_minutes=data.duration_minutes,
            rating=data.rating,
            issue_type=data.issue_type,
            idempotent_replay=False,
        ).model_dump()
        ts["outcome"] = out
        return out


def get_training_stats(horse_name: str = "all", limit_sessions: int = 30) -> dict[str, Any]:
    """Compute exact training statistics for one horse or all registered horses.

    All counts, sums, and averages are computed deterministically in Python/SQL
    so the LLM never performs mental arithmetic.

    Args:
        horse_name: One of Alkhaline, Cerise, Chiquito, Jad'Or, or ``"all"``
            for stable-wide statistics.
        limit_sessions: Maximum number of most-recent sessions to aggregate
            (between 1 and 200, default 30).

    Returns:
        A dict with ``status="ok"``, ``total_sessions``, ``total_minutes``,
        ``average_rating``, ``by_discipline``, ``by_intensity``,
        ``issue_counts``, ``horse_status``, and ``recent_sessions``; or a
        ``ToolErrorResponse`` on invalid input.
    """
    with traced_action("horse_log.get_training_stats", actor="tool", intended_args={"horse_name": horse_name, "limit_sessions": limit_sessions}) as ts:
        try:
            q = StatsQueryInput(horse_name=(horse_name or "all").strip(), limit_sessions=limit_sessions)
        except ValidationError as exc:
            err = _error("INVALID_STATS_QUERY", f"Invalid stats query: {exc.errors()[0]['msg']}.", "Pass limit_sessions between 1 and 200 and a valid horse_name or 'all'.", retryable=True)
            ts.update(status="error", error_code="INVALID_STATS_QUERY", outcome=err, matched_intent=False)
            return err

        is_all = q.horse_name.lower() in {"all", "tous", "toutes", "*"}
        canonical = None if is_all else normalize_horse_name(q.horse_name)
        if not is_all and canonical is None:
            err = _error("UNKNOWN_HORSE", f"Horse '{horse_name}' is not registered.", "Retry with 'all' or a name from valid_options.", retryable=True, valid_options=["all", *KNOWN_HORSES])
            ts.update(status="error", error_code="UNKNOWN_HORSE", outcome=err, matched_intent=False)
            return err

        store = get_store()
        with store._lock, store._connect() as conn:
            if is_all:
                rows = conn.execute(
                    "SELECT * FROM training_sessions ORDER BY session_date DESC, created_at DESC LIMIT ?",
                    (q.limit_sessions,),
                ).fetchall()
                statuses = {r["name"]: r["status"] for r in conn.execute("SELECT name, status FROM horses").fetchall()}
            else:
                rows = conn.execute(
                    "SELECT * FROM training_sessions WHERE horse_name = ? ORDER BY session_date DESC, created_at DESC LIMIT ?",
                    (canonical, q.limit_sessions),
                ).fetchall()
                st_row = conn.execute("SELECT status FROM horses WHERE name = ?", (canonical,)).fetchone()
                statuses = {canonical: (st_row["status"] if st_row else "ACTIVE")}

        total = len(rows)
        total_min = sum(int(r["duration_minutes"]) for r in rows)
        avg_rating = round(sum(int(r["rating"]) for r in rows) / total, 2) if total else 0.0
        by_disc: dict[str, int] = {}
        by_int: dict[str, int] = {}
        issues: dict[str, int] = {}
        for r in rows:
            by_disc[r["discipline"]] = by_disc.get(r["discipline"], 0) + 1
            by_int[r["intensity"]] = by_int.get(r["intensity"], 0) + 1
            if r["issue_type"] != "none":
                issues[r["issue_type"]] = issues.get(r["issue_type"], 0) + 1

        out = {
            "status": "ok",
            "scope": "all" if is_all else canonical,
            "horse_status": statuses,
            "total_sessions": total,
            "total_minutes": total_min,
            "average_rating": avg_rating,
            "by_discipline": by_disc,
            "by_intensity": by_int,
            "issue_counts": issues,
            "recent_sessions": [
                {
                    "session_id": r["session_id"],
                    "horse_name": r["horse_name"],
                    "session_date": r["session_date"],
                    "discipline": r["discipline"],
                    "duration_minutes": r["duration_minutes"],
                    "rating": r["rating"],
                    "issue_type": r["issue_type"],
                    "notes": r["notes_redacted"],
                }
                for r in rows[:5]
            ],
        }
        ts["outcome"] = {"status": "ok", "scope": out["scope"], "total_sessions": total, "total_minutes": total_min}
        return out


def get_weekly_training_plan(horse_name: str) -> dict[str, Any]:
    """Fetch a horse's current status, next planned session, and weekly schedule.

    Args:
        horse_name: Registered horse name (Alkhaline, Cerise, Chiquito, Jad'Or).

    Returns:
        A dict with ``status="ok"``, ``horse_name``, ``horse_status``,
        ``next_planned_session``, and ``weekly_plan``; or a
        ``ToolErrorResponse`` if the horse is unknown.
    """
    with traced_action("horse_log.get_weekly_training_plan", actor="tool", intended_args={"horse_name": horse_name}) as ts:
        try:
            q = PlanQueryInput(horse_name=(horse_name or "").strip())
        except ValidationError as exc:
            err = _error("INVALID_PLAN_QUERY", f"Invalid horse_name: {exc.errors()[0]['msg']}.", "Provide a registered horse name from valid_options.", retryable=True, valid_options=list(KNOWN_HORSES))
            ts.update(status="error", error_code="INVALID_PLAN_QUERY", outcome=err, matched_intent=False)
            return err

        canonical = normalize_horse_name(q.horse_name)
        if canonical is None:
            err = _error("UNKNOWN_HORSE", f"Horse '{horse_name}' is not registered.", "Retry with a horse name from valid_options.", retryable=True, valid_options=list(KNOWN_HORSES))
            ts.update(status="error", error_code="UNKNOWN_HORSE", outcome=err, matched_intent=False)
            return err

        store = get_store()
        with store._lock, store._connect() as conn:
            st = conn.execute("SELECT status FROM horses WHERE name = ?", (canonical,)).fetchone()
            rows = conn.execute(
                "SELECT day_order, day_label, discipline, duration_minutes, focus, status, last_reason "
                "FROM training_plan WHERE horse_name = ? ORDER BY day_order ASC",
                (canonical,),
            ).fetchall()
        plan = [dict(r) for r in rows]
        next_sess = next((p for p in plan if p["discipline"] != "rest"), plan[0] if plan else None)
        out = {
            "status": "ok",
            "horse_name": canonical,
            "horse_status": st["status"] if st else "ACTIVE",
            "next_planned_session": next_sess,
            "weekly_plan": plan,
        }
        ts["outcome"] = {"status": "ok", "horse_name": canonical, "horse_status": out["horse_status"]}
        return out


def detect_recurring_issues(horse_name: str, issue_type: str, lookback_sessions: int = 5) -> dict[str, Any]:
    """Check whether an issue has occurred 2+ times in a horse's recent sessions.

    Args:
        horse_name: Registered horse name (Alkhaline, Cerise, Chiquito, Jad'Or).
        issue_type: Issue tag to check (e.g. stiffness, refusal_or_rushing,
            tension_or_spookiness, fatigue, health_alert, other, none).
        lookback_sessions: Number of most-recent sessions inspected (1 to 30).

    Returns:
        A dict with ``status="ok"``, ``occurrences``, ``is_recurring``
        (``True`` when ``occurrences >= 2``), and ``matching_dates``; or a
        ``ToolErrorResponse`` when arguments are invalid.
    """
    with traced_action("horse_log.detect_recurring_issues", actor="tool", intended_args={"horse_name": horse_name, "issue_type": issue_type, "lookback_sessions": lookback_sessions}) as ts:
        canonical = normalize_horse_name(horse_name)
        if canonical is None:
            err = _error("UNKNOWN_HORSE", f"Horse '{horse_name}' is not registered.", "Retry with a horse name from valid_options.", retryable=True, valid_options=list(KNOWN_HORSES))
            ts.update(status="error", error_code="UNKNOWN_HORSE", outcome=err, matched_intent=False)
            return err
        try:
            q = RecurringIssueInput(horse_name=canonical, issue_type=(issue_type or "none").strip().lower(), lookback_sessions=lookback_sessions)  # type: ignore[arg-type]
        except ValidationError as exc:
            err = _error("INVALID_ISSUE_QUERY", f"Invalid issue query: {exc.errors()[0]['msg']}.", "Use a valid issue_type from valid_options and lookback_sessions 1..30.", retryable=True, valid_options=["none", *ISSUE_PLAYBOOK.keys()])
            ts.update(status="error", error_code="INVALID_ISSUE_QUERY", outcome=err, matched_intent=False)
            return err

        if q.issue_type == "none":
            out = {"status": "ok", "horse_name": canonical, "issue_type": "none", "occurrences": 0, "is_recurring": False, "matching_dates": []}
            ts["outcome"] = out
            return out

        store = get_store()
        with store._lock, store._connect() as conn:
            rows = conn.execute(
                "SELECT session_date, issue_type FROM training_sessions WHERE horse_name = ? "
                "ORDER BY session_date DESC, created_at DESC LIMIT ?",
                (canonical, q.lookback_sessions),
            ).fetchall()
        dates = [str(r["session_date"]) for r in rows if r["issue_type"] == q.issue_type]
        out = {
            "status": "ok",
            "horse_name": canonical,
            "issue_type": q.issue_type,
            "occurrences": len(dates),
            "is_recurring": len(dates) >= 2,
            "matching_dates": dates,
        }
        ts["outcome"] = out
        return out


def update_next_planned_session(
    horse_name: str,
    new_discipline: str,
    new_duration_minutes: int,
    new_focus: str,
    reason: str,
    set_rest_hold: bool = False,
    human_approved: bool = False,
) -> dict[str, Any]:
    """Modify a horse's next planned session (or freeze the plan in REST_HOLD).

    High-stakes write tool protected by a strict **fail-closed** check: it
    refuses to execute unless ``human_approved=True`` was explicitly obtained
    via a Human-in-the-Loop (HITL) checkpoint.

    Args:
        horse_name: Registered horse name (Alkhaline, Cerise, Chiquito, Jad'Or).
        new_discipline: Replacement discipline (must be ``rest`` when
            ``set_rest_hold=True``).
        new_duration_minutes: Replacement duration in minutes (0 to 180).
        new_focus: Concrete exercise or rest/vet-check focus (PII-redacted).
        reason: Audit-trail reason linking back to the triggered session.
        set_rest_hold: When ``True``, puts the horse in ``REST_HOLD`` and
            pauses all remaining planned ridden sessions.
        human_approved: Must be ``True`` after explicit rider confirmation.

    Returns:
        A dict matching ``UpdatePlanOutput`` with before/after summary and
        ``horse_status``, or a ``ToolErrorResponse`` when blocked or invalid.
    """
    with traced_action(
        "horse_log.update_next_planned_session",
        actor="tool",
        intended_args={"horse_name": horse_name, "new_discipline": new_discipline, "set_rest_hold": set_rest_hold, "human_approved": human_approved},
    ) as ts:
        if not human_approved:
            err = _error(
                "HITL_APPROVAL_REQUIRED",
                "Cannot modify the training plan without explicit human_approved=True.",
                "Pause the workflow with RequestInput showing the Before -> After change, and call this tool only after the rider approves.",
                retryable=False,
            )
            ts.update(status="error", error_code="HITL_APPROVAL_REQUIRED", outcome=err, matched_intent=False)
            return err

        canonical = normalize_horse_name(horse_name)
        if canonical is None:
            err = _error("UNKNOWN_HORSE", f"Horse '{horse_name}' is not registered.", "Retry with a horse name from valid_options.", retryable=True, valid_options=list(KNOWN_HORSES))
            ts.update(status="error", error_code="UNKNOWN_HORSE", outcome=err, matched_intent=False)
            return err

        try:
            data = UpdatePlanInput(
                horse_name=canonical,
                new_discipline=("rest" if set_rest_hold else (new_discipline or "").strip().lower()),  # type: ignore[arg-type]
                new_duration_minutes=(0 if set_rest_hold else new_duration_minutes),
                new_focus=redact_pii(new_focus),
                reason=redact_pii(reason),
                set_rest_hold=bool(set_rest_hold),
                human_approved=True,
            )
        except ValidationError as exc:
            err = _error("INVALID_PLAN_UPDATE", f"Plan update validation failed: {exc.errors()[0]['msg']}.", "Check new_discipline, new_duration_minutes (0..180), and non-empty new_focus/reason.", retryable=True)
            ts.update(status="error", error_code="INVALID_PLAN_UPDATE", outcome=err, matched_intent=False)
            return err

        store = get_store()
        now = datetime.now(UTC).isoformat()
        with store._lock, store._connect() as conn:
            row = conn.execute(
                "SELECT * FROM training_plan WHERE horse_name = ? AND discipline != 'rest' ORDER BY day_order ASC LIMIT 1",
                (canonical,),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT * FROM training_plan WHERE horse_name = ? ORDER BY day_order ASC LIMIT 1",
                    (canonical,),
                ).fetchone()
            prev = f"{row['day_label']}: {row['discipline']} ({row['duration_minutes']} min) — {row['focus']}"
            new_status = "REST_HOLD" if data.set_rest_hold else "ACTIVE"
            if data.set_rest_hold:
                conn.execute(
                    "UPDATE training_plan SET discipline = 'rest', duration_minutes = 0, focus = ?, status = 'REST_HOLD', last_reason = ? WHERE horse_name = ?",
                    (data.new_focus, data.reason, canonical),
                )
            else:
                conn.execute(
                    "UPDATE training_plan SET discipline = ?, duration_minutes = ?, focus = ?, status = 'ADAPTED', last_reason = ? WHERE plan_id = ?",
                    (data.new_discipline, data.new_duration_minutes, data.new_focus, data.reason, row["plan_id"]),
                )
            conn.execute("UPDATE horses SET status = ?, updated_at = ? WHERE name = ?", (new_status, now, canonical))
            conn.commit()

        updated = f"{row['day_label']}: {data.new_discipline} ({data.new_duration_minutes} min) — {data.new_focus}"
        out = UpdatePlanOutput(
            horse_name=canonical,
            day_label=str(row["day_label"]),
            previous_session=prev,
            updated_session=updated,
            horse_status=new_status,  # type: ignore[arg-type]
        ).model_dump()
        ts["outcome"] = out
        return out
