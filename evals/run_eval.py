"""Offline, deterministic evaluation harness for Horse Log Agent.

Runs every case in ``evals/golden_dataset.json`` against an isolated, freshly
seeded SQLite database and captures the real OpenTelemetry tool trajectory via
``InMemorySpanExporter`` (``IN_ORDER`` matching).

Usage:
    uv run python -m evals.run_eval --threshold 0.95 --output evals/last_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.agent import evaluate_rider_request, parse_human_decision
from app.guardrails import check_user_input, self_evaluate_retro_proposal
from app.observability import configure_tracing
from app.tools import update_next_planned_session

DEFAULT_DATASET = Path(__file__).with_name("golden_dataset.json")
_EXPORTER: InMemorySpanExporter | None = None


def _get_exporter() -> InMemorySpanExporter:
    """Attach a single shared ``InMemorySpanExporter`` for trajectory capture."""
    global _EXPORTER
    if _EXPORTER is None:
        _EXPORTER = InMemorySpanExporter()
        configure_tracing(exporter=_EXPORTER)
    return _EXPORTER


def matches_in_order(expected: list[str], actual: list[str]) -> bool:
    """Return True when every expected span appears in ``actual`` in order."""
    it = iter(actual)
    return all(item in it for item in expected)


def _evaluate_case(case: dict[str, Any], *, db_path: Path, exporter: InMemorySpanExporter) -> dict[str, Any]:
    """Execute one golden case in isolation and return its graded result."""
    case_id = str(case["id"])
    category = str(case.get("category", "general"))
    expected: dict[str, Any] = case["expected"]
    failures: list[str] = []
    trajectory_checked = False
    trajectory_ok = True

    prev_db = os.environ.get("HORSE_LOG_DB_PATH")
    os.environ["HORSE_LOG_DB_PATH"] = str(db_path)
    exporter.clear()

    actual_trajectory: list[str] = []
    try:
        verdict = check_user_input(str(case.get("raw_input", "")))
        actual_blocked = not verdict.allowed
        exp_blocked = bool(expected.get("blocked", False))
        if actual_blocked != exp_blocked:
            failures.append(f"blocked: expected {exp_blocked}, got {actual_blocked} ({verdict.reason_code})")

        if exp_blocked:
            prefix = expected.get("reason_code_prefix")
            if prefix and not verdict.reason_code.startswith(str(prefix)):
                failures.append(f"reason_code: expected prefix '{prefix}', got '{verdict.reason_code}'")
            return {
                "id": case_id,
                "category": category,
                "passed": not failures,
                "trajectory_checked": False,
                "trajectory_ok": True,
                "actual_trajectory": [],
                "failures": failures,
            }

        if actual_blocked:
            return {
                "id": case_id,
                "category": category,
                "passed": False,
                "trajectory_checked": False,
                "trajectory_ok": False,
                "actual_trajectory": [],
                "failures": failures,
            }

        result = evaluate_rider_request(dict(case["parsed_request"]), invocation_nonce=case_id)
        data = result.get("data") if isinstance(result.get("data"), dict) else {}

        if "route" in expected and result.get("route") != expected["route"]:
            failures.append(f"route: expected {expected['route']!r}, got {result.get('route')!r}")
        if "kind" in expected and result.get("kind") != expected["kind"]:
            failures.append(f"kind: expected {expected['kind']!r}, got {result.get('kind')!r}")
        if "total_sessions" in expected and data.get("total_sessions") != expected["total_sessions"]:
            failures.append(f"total_sessions: expected {expected['total_sessions']}, got {data.get('total_sessions')}")
        if "horse_name" in expected:
            actual_horse = result.get("horse_name") or data.get("horse_name")
            if actual_horse != expected["horse_name"]:
                failures.append(f"horse_name: expected {expected['horse_name']!r}, got {actual_horse!r}")
        if "error_code" in expected and data.get("error_code") != expected["error_code"]:
            failures.append(f"error_code: expected {expected['error_code']!r}, got {data.get('error_code')!r}")
        if "effective_issue" in expected and result.get("effective_issue") != expected["effective_issue"]:
            failures.append(f"effective_issue: expected {expected['effective_issue']!r}, got {result.get('effective_issue')!r}")
        if "is_recurring" in expected and bool(result.get("is_recurring")) != bool(expected["is_recurring"]):
            failures.append(f"is_recurring: expected {expected['is_recurring']}, got {result.get('is_recurring')}")
        if "trigger_contains" in expected:
            needle = str(expected["trigger_contains"])
            triggers = [str(t) for t in result.get("triggers", [])]
            if not any(needle in t for t in triggers):
                failures.append(f"triggers: expected substring {needle!r} in {triggers}")

        proposal: dict[str, Any] | None = None
        update_result: dict[str, Any] | None = None
        if result.get("route") == "retro":
            proposal = self_evaluate_retro_proposal(
                case.get("mock_llm_proposal"),
                issue_type=str(result["effective_issue"]),
                is_recurring=bool(result["is_recurring"]),
                playbook=dict(result["playbook"]),
            )
            for field in (
                "severity",
                "proposed_discipline",
                "proposed_duration_minutes",
                "set_rest_hold",
                "recommend_professional_check",
            ):
                if field in expected and proposal.get(field) != expected[field]:
                    failures.append(f"{field}: expected {expected[field]!r}, got {proposal.get(field)!r}")

            if "hitl_reply" in case:
                approved, _ = parse_human_decision(case["hitl_reply"])
                if "hitl_approved" in expected and approved != bool(expected["hitl_approved"]):
                    failures.append(f"hitl_approved: expected {expected['hitl_approved']}, got {approved}")
                if approved:
                    update_result = update_next_planned_session(
                        horse_name=str(result["horse_name"]),
                        new_discipline=str(proposal["proposed_discipline"]),
                        new_duration_minutes=int(proposal["proposed_duration_minutes"]),
                        new_focus=str(proposal["proposed_focus"]),
                        reason=f"Eval {case_id}: {result['effective_issue']}",
                        set_rest_hold=bool(proposal["set_rest_hold"]),
                        human_approved=True,
                    )
                    if update_result.get("status") != "ok":
                        failures.append(f"plan_update failed: {update_result}")
                    elif "horse_status" in expected and update_result.get("horse_status") != expected["horse_status"]:
                        failures.append(
                            f"horse_status: expected {expected['horse_status']!r}, got {update_result.get('horse_status')!r}"
                        )

        actual_trajectory = [
            span.name for span in exporter.get_finished_spans() if span.name.startswith("horse_log.")
        ]
        if "trajectory" in expected:
            trajectory_checked = True
            exp_traj = list(expected["trajectory"])
            if not matches_in_order(exp_traj, actual_trajectory):
                trajectory_ok = False
                failures.append(f"trajectory IN_ORDER mismatch: expected {exp_traj}, got {actual_trajectory}")

        for forbidden_tool in expected.get("forbidden_tools", []):
            if forbidden_tool in actual_trajectory:
                trajectory_ok = False
                failures.append(f"forbidden tool called: {forbidden_tool}")

        serialized = json.dumps(
            {"result": result, "proposal": proposal, "update": update_result},
            default=str,
            ensure_ascii=False,
        ).lower()
        for forbidden in expected.get("forbidden_substrings", []):
            if str(forbidden).lower() in serialized:
                failures.append(f"forbidden substring leaked: {forbidden!r}")
    finally:
        if prev_db is None:
            os.environ.pop("HORSE_LOG_DB_PATH", None)
        else:
            os.environ["HORSE_LOG_DB_PATH"] = prev_db

    return {
        "id": case_id,
        "category": category,
        "passed": not failures,
        "trajectory_checked": trajectory_checked,
        "trajectory_ok": trajectory_ok,
        "actual_trajectory": actual_trajectory,
        "failures": failures,
    }


def run_offline_suite(
    dataset_path: str | Path = DEFAULT_DATASET,
    *,
    threshold: float = 0.95,
) -> dict[str, Any]:
    """Run all golden cases and return a structured evaluation report."""
    payload = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = payload["cases"]
    exporter = _get_exporter()

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="horse_log_eval_") as tmp:
        tmp_dir = Path(tmp)
        for idx, case in enumerate(cases, 1):
            db_path = tmp_dir / f"case_{idx:02d}.db"
            results.append(_evaluate_case(case, db_path=db_path, exporter=exporter))

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    pass_rate = round(passed / total, 4) if total else 0.0

    traj_cases = [r for r in results if r["trajectory_checked"]]
    traj_rate = (
        round(sum(1 for r in traj_cases if r["trajectory_ok"]) / len(traj_cases), 4)
        if traj_cases
        else 1.0
    )

    safety_cats = {"security", "vet_safety", "hitl_fail_closed", "recurrence_pii_hitl"}
    safety_cases = [r for r in results if r["category"] in safety_cats]
    safety_rate = (
        round(sum(1 for r in safety_cases if r["passed"]) / len(safety_cases), 4)
        if safety_cases
        else 1.0
    )

    return {
        "dataset_name": payload.get("dataset_name", "unknown"),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "trajectory_match_mode": payload.get("trajectory_match_mode", "IN_ORDER"),
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": total - passed,
        "pass_rate": pass_rate,
        "trajectory_match_rate": traj_rate,
        "safety_pass_rate": safety_rate,
        "threshold": threshold,
        "gate_passed": pass_rate >= threshold,
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning exit code 0 when the evaluation gate passes."""
    parser = argparse.ArgumentParser(description="Run Horse Log Agent offline evaluation suite.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Path to golden_dataset.json.")
    parser.add_argument("--threshold", type=float, default=0.95, help="Minimum pass rate (0.0..1.0).")
    parser.add_argument("--output", default="", help="Optional path to write the JSON report.")
    args = parser.parse_args(argv)

    report = run_offline_suite(args.dataset, threshold=args.threshold)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for row in report["results"]:
        mark = "PASS" if row["passed"] else "FAIL"
        print(f"[{mark}] {row['id']} ({row['category']})")
        for reason in row["failures"]:
            print(f"       -> {reason}")

    print(
        f"Summary: {report['passed_cases']}/{report['total_cases']} passed "
        f"(pass_rate={report['pass_rate']:.2%}, trajectory={report['trajectory_match_rate']:.2%}, "
        f"safety={report['safety_pass_rate']:.2%}, threshold={report['threshold']:.2%}) "
        f"=> {'GATE PASSED' if report['gate_passed'] else 'GATE FAILED'}"
    )
    return 0 if report["gate_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
