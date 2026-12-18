"""Persistent session/memory factories, compaction helper, and async memory."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from google.adk.memory import (
    BaseMemoryService,
    InMemoryMemoryService,
    SqliteMemoryService,
    VertexAiMemoryBankService,
)
from google.adk.sessions import (
    BaseSessionService,
    DatabaseSessionService,
    InMemorySessionService,
    VertexAiSessionService,
)

from .observability import get_logger, get_tracer, redact_pii
from .tools import HorseLogStore, get_store

logger = get_logger("memory")


def build_session_service(
    *,
    backend: str | None = None,
    db_url: str | None = None,
) -> BaseSessionService:
    """Create the ADK session service (persistent SQLite/PostgreSQL by default)."""
    mode = (backend or os.getenv("SESSION_BACKEND", "database")).strip().lower()
    if mode == "vertex":
        project = os.getenv("GOOGLE_CLOUD_PROJECT")
        if not project:
            raise ValueError("SESSION_BACKEND=vertex requires GOOGLE_CLOUD_PROJECT.")
        return VertexAiSessionService(
            project=project,
            location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-east1"),
            agent_engine_id=os.getenv("AGENT_ENGINE_ID") or None,
        )
    if mode == "memory":
        return InMemorySessionService()

    resolved_url = db_url or os.getenv("SESSION_DB_URL", "sqlite+aiosqlite:///./data/sessions.db")
    if resolved_url.startswith("sqlite"):
        Path(os.getenv("DATA_DIR", "data")).mkdir(parents=True, exist_ok=True)
    return DatabaseSessionService(db_url=resolved_url)


def build_memory_service(
    *,
    backend: str | None = None,
    db_path: str | None = None,
) -> BaseMemoryService:
    """Create the ADK long-term memory service (SQLite locally, Memory Bank on GCP)."""
    mode = (backend or os.getenv("MEMORY_BACKEND", "sqlite")).strip().lower()
    if mode == "vertex":
        project = os.getenv("GOOGLE_CLOUD_PROJECT")
        if not project:
            raise ValueError("MEMORY_BACKEND=vertex requires GOOGLE_CLOUD_PROJECT.")
        return VertexAiMemoryBankService(
            project=project,
            location=os.getenv("GOOGLE_CLOUD_LOCATION", "us-east1"),
            agent_engine_id=os.getenv("AGENT_ENGINE_ID") or None,
        )
    if mode == "memory":
        return InMemoryMemoryService()

    path = Path(db_path or os.getenv("MEMORY_DB_PATH", "./data/adk_memory.db"))
    path.parent.mkdir(parents=True, exist_ok=True)
    return SqliteMemoryService(db_path=path)


def estimate_tokens(text: str) -> int:
    """Approximate token count (~4 characters per token)."""
    return max(1, (len(text) + 3) // 4) if text else 0


def compact_history_window(
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 2_000,
    keep_recent: int = 4,
) -> list[dict[str, str]]:
    """Compact older turns into one PII-redacted summary when over ``max_tokens``.

    Complements ADK's ``EventsCompactionConfig`` configured on ``App``.
    """
    if not messages:
        return []
    total = sum(estimate_tokens(m.get("content", "")) for m in messages)
    if total <= max_tokens or len(messages) <= keep_recent:
        return list(messages)

    split = max(0, len(messages) - max(1, keep_recent))
    older, recent = messages[:split], list(messages[split:])
    snippets = []
    for item in older:
        cleaned = redact_pii(item.get("content", "")).replace("\n", " ").strip()
        snippets.append(f"[{item.get('role', 'user')}] {cleaned[:110]}")
    summary = f"Compacted summary of {len(older)} earlier turn(s): " + " | ".join(snippets)
    recent_tokens = sum(estimate_tokens(m.get("content", "")) for m in recent)
    max_chars = max(80, (max_tokens - recent_tokens) * 4)
    if len(summary) > max_chars:
        summary = summary[: max_chars - 3] + "..."
    return [{"role": "system", "content": summary}, *recent]


class AsyncMemoryConsolidator:
    """Non-blocking background worker saving PII-scrubbed horse memories.

    Uses ``asyncio.create_task`` + ``asyncio.to_thread`` so the rider gets an
    immediate reply without waiting for memory generation or disk/API writes.
    """

    def __init__(self, store: HorseLogStore | None = None) -> None:
        self._store = store
        self._pending: set[asyncio.Task[str | None]] = set()

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    async def consolidate(
        self,
        *,
        horse_name: str,
        rider_contact: str,
        memory_type: str,
        summary: str,
        memory_service: BaseMemoryService | None = None,
        session: Any | None = None,
    ) -> str | None:
        """Scrub PII and persist a consolidated memory entry asynchronously."""
        with get_tracer().start_as_current_span("memory.consolidate_async") as span:
            span.set_attribute("horse.name", horse_name)
            span.set_attribute("memory.type", memory_type)
            try:
                store = self._store if self._store is not None else get_store()
                mem_id = await asyncio.to_thread(
                    store.save_memory,
                    horse_name=horse_name,
                    rider_contact=rider_contact,
                    memory_type=memory_type,
                    summary=redact_pii(summary),
                )
                if memory_service is not None and session is not None:
                    await memory_service.add_session_to_memory(session)
                logger.info(
                    "Async memory consolidated",
                    extra={"event_type": "memory_consolidated", "memory_id": mem_id, "horse_name": horse_name, "memory_type": memory_type},
                )
                return mem_id
            except Exception as exc:  # noqa: BLE001 - never crash the user-facing turn
                span.record_exception(exc)
                logger.warning(
                    "Async memory consolidation failed",
                    extra={"event_type": "memory_error", "error_type": type(exc).__name__},
                )
                return None

    def schedule(self, **kwargs: Any) -> asyncio.Task[str | None] | None:
        """Fire-and-forget consolidation on the active event loop (sync fallback)."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self.consolidate(**kwargs))
            return None
        task = loop.create_task(self.consolidate(**kwargs))
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)
        return task

    async def drain(self, timeout: float = 5.0) -> None:
        """Wait for in-flight background memory tasks (shutdown / tests)."""
        if self._pending:
            await asyncio.wait(list(self._pending), timeout=timeout)


memory_consolidator = AsyncMemoryConsolidator()
