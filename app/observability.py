"""Observability, PII redaction, and secret management for Horse Log Agent.

Covers:
1. Active PII & secret redaction (local regex + optional Google Cloud DLP).
2. Secure secret loading via Google Cloud Secret Manager (with env fallback).
3. Structured single-line JSON logging correlated with OpenTelemetry traces.
4. Distributed tracing with OpenTelemetry (optional Google Cloud Trace export).
5. Explicit Intent-vs-Outcome capture via ``traced_action`` and ``ObservabilityPlugin``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from google.adk.plugins.base_plugin import BasePlugin
from opentelemetry import trace
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.trace import Span, Status, StatusCode

if TYPE_CHECKING:
    from google.adk.agents.base_agent import BaseAgent
    from google.adk.agents.callback_context import CallbackContext
    from google.adk.agents.invocation_context import InvocationContext
    from google.adk.tools.base_tool import BaseTool
    from google.adk.tools.tool_context import ToolContext
    from google.genai import types

# ---------------------------------------------------------------------------
# 1. PII & Secret Redaction (always runs before logs, traces, and storage)
# ---------------------------------------------------------------------------

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "[REDACTED_API_KEY]",
        re.compile(r"\b(?:AIza[0-9A-Za-z\-_]{30,}|sk-[A-Za-z0-9\-_]{20,}|ghp_[A-Za-z0-9]{20,})\b"),
    ),
    ("[REDACTED_TOKEN]", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*")),
    ("[REDACTED_IBAN]", re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]){11,30}\b")),
    ("[REDACTED_SSN]", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("[REDACTED_CARD]", re.compile(r"\b(?:\d[ -]*?){13,19}\b")),
    (
        "[REDACTED_PHONE]",
        re.compile(
            r"(?<!\w)(?:\+\d{1,3}[\s.-]?)(?:\(?\d{1,4}\)?[\s.-]?){2,5}\d{2,4}(?!\w)"
            r"|(?<!\w)0[1-9](?:[\s.-]\d{2}){4}(?!\w)"
            r"|(?<!\w)(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
        ),
    ),
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SENSITIVE_KEYS = frozenset(
    {"api_key", "authorization", "card_number", "gemini_api_key", "google_api_key", "iban", "password", "secret", "ssn", "token"}
)


def _is_truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _looks_like_card(candidate: str) -> bool:
    digits = [int(c) for c in candidate if c.isdigit()]
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    for idx, d in enumerate(reversed(digits)):
        if idx % 2 == 1:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0 or bool(re.fullmatch(r"\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{4}", candidate.strip()))


def _redact_with_cloud_dlp(text: str, project_id: str) -> str | None:
    """Optional second-pass scrubbing with Google Cloud Sensitive Data Protection."""
    try:
        from google.cloud import dlp_v2

        client = dlp_v2.DlpServiceClient()
        info_types = [{"name": n} for n in ("EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD_NUMBER", "IBAN_CODE")]
        resp = client.deidentify_content(
            request={
                "parent": f"projects/{project_id}/locations/global",
                "deidentify_config": {
                    "info_type_transformations": {
                        "transformations": [{"primitive_transformation": {"replace_with_info_type_config": {}}}]
                    }
                },
                "inspect_config": {"info_types": info_types},
                "item": {"value": text},
            }
        )
        return resp.item.value
    except Exception:  # noqa: BLE001 - safe fallback to deterministic local scrubber
        return None


def redact_pii(text: str, *, redact_emails: bool = True) -> str:
    """Scrub emails, phone numbers, cards, IBANs, SSNs, and API keys from text."""
    if not text:
        return text
    cleaned = text
    for placeholder, pattern in _PII_PATTERNS:
        if placeholder == "[REDACTED_CARD]":
            cleaned = pattern.sub(lambda m, ph=placeholder: ph if _looks_like_card(m.group(0)) else m.group(0), cleaned)
        elif placeholder == "[REDACTED_PHONE]":
            cleaned = pattern.sub(
                lambda m, ph=placeholder: m.group(0)
                if _ISO_DATE_RE.match(m.group(0).strip()) or not (9 <= sum(c.isdigit() for c in m.group(0)) <= 15)
                else ph,
                cleaned,
            )
        else:
            cleaned = pattern.sub(placeholder, cleaned)
    if redact_emails:
        cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    if redact_emails and _is_truthy(os.getenv("ENABLE_CLOUD_DLP")) and (proj := os.getenv("GOOGLE_CLOUD_PROJECT")):
        dlp_out = _redact_with_cloud_dlp(cleaned, proj)
        if dlp_out is not None:
            return dlp_out
    return cleaned


def redact_payload(value: Any, *, redact_emails: bool = True) -> Any:
    """Recursively redact PII and sensitive dictionary keys from JSON-like data."""
    if isinstance(value, str):
        return redact_pii(value, redact_emails=redact_emails)
    if isinstance(value, dict):
        return {
            str(k): ("[REDACTED_SECRET]" if str(k).lower() in _SENSITIVE_KEYS else redact_payload(v, redact_emails=redact_emails))
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return [redact_payload(v, redact_emails=redact_emails) for v in value]
    return value


def pseudonymize_identifier(identifier: str, *, salt: str | None = None) -> str:
    """Hash a rider email/ID into a stable, non-reversible ``rider_<hash>`` ref."""
    norm = (identifier or "demo-rider").strip().lower()
    if re.fullmatch(r"rider_[0-9a-f]{12}", norm):
        return norm
    eff_salt = salt or os.getenv("PII_HASH_SALT", "horse-log-demo-salt-override-in-prod")
    return "rider_" + hashlib.sha256(f"{eff_salt}:{norm}".encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# 2. Secure Secret Management (Google Cloud Secret Manager + env fallback)
# ---------------------------------------------------------------------------

_secret_lock = threading.Lock()
_secret_cache: dict[str, tuple[str, float]] = {}


def get_secret(
    env_var: str,
    *,
    secret_id: str | None = None,
    project_id: str | None = None,
    version: str = "latest",
    required: bool = False,
    ttl_seconds: float = 300.0,
) -> str | None:
    """Load a secret from Secret Manager (when enabled) or environment variables.

    Secret values are never logged or embedded in error messages.
    """
    sid = secret_id or env_var.lower().replace("_", "-")
    proj = project_id or os.getenv("GOOGLE_CLOUD_PROJECT")
    if _is_truthy(os.getenv("USE_SECRET_MANAGER")) and proj:
        cache_key = f"{proj}:{sid}:{version}"
        now = time.monotonic()
        with _secret_lock:
            cached = _secret_cache.get(cache_key)
            if cached and cached[1] > now:
                return cached[0]
        try:
            from google.cloud import secretmanager

            client = secretmanager.SecretManagerServiceClient()
            name = f"projects/{proj}/secrets/{sid}/versions/{version}"
            val = client.access_secret_version(request={"name": name}).payload.data.decode("utf-8").strip()
            if val:
                with _secret_lock:
                    _secret_cache[cache_key] = (val, now + ttl_seconds)
                return val
        except Exception as exc:  # noqa: BLE001 - fall back to env without leaking value
            get_logger("secrets").warning(
                "Secret Manager lookup failed; falling back to env",
                extra={"event_type": "secret_manager_fallback", "secret_id": sid, "error_type": type(exc).__name__},
            )

    val = os.getenv(env_var, "").strip()
    if val:
        return val
    if required:
        raise RuntimeError(f"Missing required secret '{env_var}' (Secret Manager ID '{sid}').")
    return None


def mask_secret(value: str | None) -> str:
    """Return a non-sensitive placeholder showing only whether a secret is set."""
    return f"<redacted:{len(value)} chars>" if value else "<unset>"


def bootstrap_runtime_secrets() -> None:
    """Hydrate ``GEMINI_API_KEY`` from Secret Manager when ``USE_SECRET_MANAGER=true``."""
    if not os.getenv("GEMINI_API_KEY") and _is_truthy(os.getenv("USE_SECRET_MANAGER")):
        key = get_secret("GEMINI_API_KEY", secret_id="gemini-api-key")
        if key:
            os.environ["GEMINI_API_KEY"] = key


# ---------------------------------------------------------------------------
# 3. Structured JSON Logging & 4. OpenTelemetry Distributed Tracing
# ---------------------------------------------------------------------------

_STD_ATTRS = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys())
_tracing_ready = False


class JsonLogFormatter(logging.Formatter):
    """Emit single-line, PII-redacted JSON logs correlated with active OTel spans."""

    def __init__(self, service_name: str = "horse-log-agent") -> None:
        super().__init__()
        self.service_name = service_name

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "service": self.service_name,
            "environment": os.getenv("APP_ENV", "local"),
            "message": redact_pii(record.getMessage()),
        }
        span_ctx = trace.get_current_span().get_span_context()
        if span_ctx is not None and span_ctx.is_valid:
            tid = format(span_ctx.trace_id, "032x")
            sid = format(span_ctx.span_id, "016x")
            payload["trace_id"] = tid
            payload["span_id"] = sid
            if proj := os.getenv("GOOGLE_CLOUD_PROJECT"):
                payload["logging.googleapis.com/trace"] = f"projects/{proj}/traces/{tid}"
                payload["logging.googleapis.com/spanId"] = sid
        for k, v in record.__dict__.items():
            if k not in _STD_ATTRS and k not in {"message", "asctime"}:
                payload[k] = redact_payload(v)
        if record.exc_info:
            payload["exception"] = redact_pii(self.formatException(record.exc_info))
        return json.dumps(payload, default=str, ensure_ascii=False)


def get_logger(name: str = "horse_log_agent") -> logging.Logger:
    """Return a structured JSON logger under the ``horse_log_agent`` namespace."""
    root = logging.getLogger("horse_log_agent")
    root.setLevel(getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO))
    if not any(isinstance(h.formatter, JsonLogFormatter) for h in root.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JsonLogFormatter())
        root.addHandler(handler)
    root.propagate = False
    return root if name == "horse_log_agent" else logging.getLogger(f"horse_log_agent.{name}")


def configure_tracing(*, exporter: SpanExporter | None = None) -> TracerProvider:
    """Configure OpenTelemetry ``TracerProvider`` (Cloud Trace when enabled)."""
    global _tracing_ready
    current = trace.get_tracer_provider()
    if isinstance(current, TracerProvider):
        provider = current
    else:
        resource = Resource.create(
            {SERVICE_NAME: os.getenv("SERVICE_NAME", "horse-log-agent"), "deployment.environment": os.getenv("APP_ENV", "local")}
        )
        provider = TracerProvider(resource=resource)
        trace.set_tracer_provider(provider)

    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        return provider
    if _tracing_ready:
        return provider

    if _is_truthy(os.getenv("ENABLE_CLOUD_TRACE")) and (proj := os.getenv("GOOGLE_CLOUD_PROJECT")):
        try:
            from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter

            provider.add_span_processor(BatchSpanProcessor(CloudTraceSpanExporter(project_id=proj)))
        except Exception as exc:  # noqa: BLE001
            get_logger("tracing").warning(
                "Cloud Trace exporter unavailable",
                extra={"event_type": "tracing_error", "error_type": type(exc).__name__},
            )
    _tracing_ready = True
    return provider


def get_tracer(name: str = "horse_log_agent") -> trace.Tracer:
    """Return the application OpenTelemetry tracer."""
    configure_tracing()
    return trace.get_tracer(name)


# ---------------------------------------------------------------------------
# 5. Intent vs. Outcome Capture (context manager + ADK BasePlugin)
# ---------------------------------------------------------------------------


def log_intent(
    *,
    action_name: str,
    actor: str,
    intended_args: dict[str, Any] | None = None,
    rationale: str | None = None,
) -> tuple[str, float]:
    """Record what an agent/tool *intends* to do before executing it."""
    action_id = f"act_{uuid.uuid4().hex[:12]}"
    started = time.monotonic()
    get_logger("audit").info(
        f"Intent: {action_name}",
        extra={
            "event_type": "action_intent",
            "phase": "intent",
            "action_id": action_id,
            "action_name": action_name,
            "actor": actor,
            "intended_args": redact_payload(intended_args or {}),
            "rationale": redact_pii(rationale) if rationale else None,
        },
    )
    return action_id, started


def log_outcome(
    *,
    action_id: str,
    action_name: str,
    actor: str,
    started_at: float,
    status: str,
    actual_outcome: Any = None,
    matched_intent: bool = True,
    error_code: str | None = None,
) -> None:
    """Record the *actual* outcome after an agent/tool finishes or fails."""
    duration_ms = round((time.monotonic() - started_at) * 1000.0, 2)
    level = logging.INFO if status in {"ok", "completed", "paused"} else logging.WARNING
    get_logger("audit").log(
        level,
        f"Outcome: {action_name} -> {status}",
        extra={
            "event_type": "action_outcome",
            "phase": "outcome",
            "action_id": action_id,
            "action_name": action_name,
            "actor": actor,
            "status": status,
            "matched_intent": matched_intent,
            "error_code": error_code,
            "duration_ms": duration_ms,
            "actual_outcome": redact_payload(actual_outcome),
        },
    )


@contextmanager
def traced_action(
    action_name: str,
    *,
    actor: str,
    intended_args: dict[str, Any] | None = None,
    rationale: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Wrap an operation in one OpenTelemetry span plus paired intent/outcome logs."""
    with get_tracer().start_as_current_span(action_name) as span:
        action_id, started = log_intent(
            action_name=action_name, actor=actor, intended_args=intended_args, rationale=rationale
        )
        span.set_attribute("agent.actor", actor)
        span.set_attribute("agent.action_id", action_id)
        if intended_args:
            span.set_attribute("agent.intended_args", json.dumps(redact_payload(intended_args), default=str)[:800])
        state: dict[str, Any] = {"status": "ok", "outcome": None, "matched_intent": True, "error_code": None}
        try:
            yield state
        except Exception as exc:
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            log_outcome(
                action_id=action_id,
                action_name=action_name,
                actor=actor,
                started_at=started,
                status="error",
                actual_outcome={"error_type": type(exc).__name__},
                matched_intent=False,
                error_code=type(exc).__name__,
            )
            raise
        status = str(state.get("status", "ok"))
        span.set_attribute("agent.outcome_status", status)
        span.set_status(Status(StatusCode.ERROR, str(state.get("error_code") or "error")) if status == "error" else Status(StatusCode.OK))
        log_outcome(
            action_id=action_id,
            action_name=action_name,
            actor=actor,
            started_at=started,
            status=status,
            actual_outcome=state.get("outcome"),
            matched_intent=bool(state.get("matched_intent", True)),
            error_code=state.get("error_code"),
        )


class ObservabilityPlugin(BasePlugin):
    """ADK plugin capturing spans and intent-vs-outcome logs for runs, agents, and tools."""

    def __init__(self, name: str = "observability_plugin") -> None:
        super().__init__(name=name)
        self._active: dict[str, tuple[str, float, Span]] = {}

    def _start(self, key: str, span_name: str, actor: str, args: dict[str, Any] | None = None) -> None:
        span = get_tracer().start_span(span_name)
        span.set_attribute("adk.actor", actor)
        action_id, started = log_intent(action_name=span_name, actor=actor, intended_args=args)
        self._active[key] = (action_id, started, span)

    def _end(self, key: str, span_name: str, actor: str, status: str, outcome: Any = None, error: Exception | None = None) -> None:
        entry = self._active.pop(key, None)
        if entry is None:
            return
        action_id, started, span = entry
        if error is not None:
            span.record_exception(error)
            span.set_status(Status(StatusCode.ERROR, type(error).__name__))
        else:
            span.set_status(Status(StatusCode.ERROR, status) if status == "error" else Status(StatusCode.OK))
        span.end()
        log_outcome(
            action_id=action_id,
            action_name=span_name,
            actor=actor,
            started_at=started,
            status=status,
            actual_outcome=outcome,
            matched_intent=(status != "error"),
            error_code=type(error).__name__ if error else (outcome.get("error_code") if isinstance(outcome, dict) else None),
        )

    async def before_run_callback(self, *, invocation_context: InvocationContext) -> types.Content | None:
        inv = str(getattr(invocation_context, "invocation_id", "inv"))
        self._start(f"run:{inv}", "horse_log.invocation", "runner", {"invocation_id": inv})
        return None

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        inv = str(getattr(invocation_context, "invocation_id", "inv"))
        self._end(f"run:{inv}", "horse_log.invocation", "runner", "completed")

    async def on_run_error_callback(self, *, invocation_context: InvocationContext, error: Exception) -> None:
        inv = str(getattr(invocation_context, "invocation_id", "inv"))
        self._end(f"run:{inv}", "horse_log.invocation", "runner", "error", error=error)

    async def before_agent_callback(self, *, agent: BaseAgent, callback_context: CallbackContext) -> types.Content | None:
        inv = str(getattr(callback_context, "invocation_id", "inv"))
        self._start(f"agent:{inv}:{agent.name}", f"agent.{agent.name}", agent.name)
        return None

    async def after_agent_callback(self, *, agent: BaseAgent, callback_context: CallbackContext) -> types.Content | None:
        inv = str(getattr(callback_context, "invocation_id", "inv"))
        self._end(f"agent:{inv}:{agent.name}", f"agent.{agent.name}", agent.name, "completed")
        return None

    async def on_agent_error_callback(self, *, agent: BaseAgent, callback_context: CallbackContext, error: Exception) -> None:
        inv = str(getattr(callback_context, "invocation_id", "inv"))
        self._end(f"agent:{inv}:{agent.name}", f"agent.{agent.name}", agent.name, "error", error=error)

    async def before_tool_callback(self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext) -> dict[str, Any] | None:
        inv = str(getattr(tool_context, "invocation_id", "inv"))
        fc = getattr(tool_context, "function_call_id", None) or tool.name
        actor = str(getattr(tool_context, "agent_name", "agent"))
        self._start(f"tool:{inv}:{fc}", f"tool.{tool.name}", actor, tool_args)
        return None

    async def after_tool_callback(self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext, result: dict[str, Any]) -> dict[str, Any] | None:
        del tool_args
        inv = str(getattr(tool_context, "invocation_id", "inv"))
        fc = getattr(tool_context, "function_call_id", None) or tool.name
        actor = str(getattr(tool_context, "agent_name", "agent"))
        status = str(result.get("status", "ok")) if isinstance(result, dict) else "ok"
        self._end(f"tool:{inv}:{fc}", f"tool.{tool.name}", actor, status, outcome=result)
        return None

    async def on_tool_error_callback(self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext, error: Exception) -> dict[str, Any] | None:
        del tool_args
        inv = str(getattr(tool_context, "invocation_id", "inv"))
        fc = getattr(tool_context, "function_call_id", None) or tool.name
        actor = str(getattr(tool_context, "agent_name", "agent"))
        self._end(f"tool:{inv}:{fc}", f"tool.{tool.name}", actor, "error", error=error)
        return None
