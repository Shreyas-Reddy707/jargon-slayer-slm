"""Strict zero-leniency Exact Match scorer and error analyzer for Jargon Slayer SLM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REQUIRED_KEYS = ("item", "quantity", "unit", "color", "urgency", "intent")
REQUIRED_KEY_SET = set(REQUIRED_KEYS)

DEFAULT_BASE_PREDS = Path("results/base_predictions.jsonl")
DEFAULT_FAILED_PREDS = Path("results/failed_run_predictions.jsonl")
DEFAULT_ADAPTED_PREDS = Path("results/adapted_predictions.jsonl")
DEFAULT_METRICS_OUT = Path("results/metrics.json")
DEFAULT_ERRORS_OUT = Path("results/error_analysis.json")


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def values_match(pred_val: Any, target_val: Any) -> bool:
    """Strict type-aware equality with int/float equivalence for numeric fields."""
    if pred_val is None or target_val is None:
        return pred_val is None and target_val is None
    if _is_number(pred_val) and _is_number(target_val):
        return float(pred_val) == float(target_val)
    if type(pred_val) is not type(target_val):
        return False
    return pred_val == target_val


def score_record(raw_output: str, target: dict[str, Any]) -> dict[str, Any]:
    """Score a single prediction with zero-leniency JSON parsing."""
    stripped = raw_output.strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return {
            "valid_json": False,
            "exact_match": False,
            "parsed": None,
            "field_matches": {k: False for k in REQUIRED_KEYS},
            "failure_reason": f"invalid_json: {exc.msg}",
        }

    if not isinstance(parsed, dict):
        return {
            "valid_json": True,
            "exact_match": False,
            "parsed": parsed,
            "field_matches": {k: False for k in REQUIRED_KEYS},
            "failure_reason": f"not_a_dict: {type(parsed).__name__}",
        }

    pred_keys = set(parsed.keys())
    if pred_keys != REQUIRED_KEY_SET:
        missing = sorted(REQUIRED_KEY_SET - pred_keys)
        extra = sorted(pred_keys - REQUIRED_KEY_SET)
        field_matches = {
            k: (k in parsed and values_match(parsed[k], target[k])) for k in REQUIRED_KEYS
        }
        return {
            "valid_json": True,
            "exact_match": False,
            "parsed": parsed,
            "field_matches": field_matches,
            "failure_reason": f"key_mismatch: missing={missing}, extra={extra}",
        }

    field_matches = {k: values_match(parsed[k], target[k]) for k in REQUIRED_KEYS}
    mismatched = [
        f"{k} (got={parsed[k]!r}, expected={target[k]!r})"
        for k in REQUIRED_KEYS
        if not field_matches[k]
    ]
    exact_match = len(mismatched) == 0
    return {
        "valid_json": True,
        "exact_match": exact_match,
        "parsed": parsed,
        "field_matches": field_matches,
        "failure_reason": None if exact_match else "value_mismatch: " + "; ".join(mismatched),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def evaluate_file(pred_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a prediction JSONL file and return summary metrics + per-record scores."""
    records = _load_jsonl(pred_path)
    total = len(records)
    if total == 0:
        raise ValueError(f"Prediction file is empty: {pred_path}")

    valid_json_count = 0
    exact_match_count = 0
    field_correct = {k: 0 for k in REQUIRED_KEYS}
    latencies: list[float] = []
    scored_rows: list[dict[str, Any]] = []

    for rec in records:
        res = score_record(rec["raw_output"], rec["target"])
        if res["valid_json"]:
            valid_json_count += 1
        if res["exact_match"]:
            exact_match_count += 1
        for k in REQUIRED_KEYS:
            if res["field_matches"][k]:
                field_correct[k] += 1
        if rec.get("latency_ms") is not None:
            latencies.append(float(rec["latency_ms"]))

        scored_rows.append({"record": rec, "score": res})

    metrics = {
        "prediction_file": str(pred_path),
        "total_records": total,
        "exact_match_count": exact_match_count,
        "exact_match_pct": round(100.0 * exact_match_count / total, 2),
        "valid_json_count": valid_json_count,
        "valid_json_rate_pct": round(100.0 * valid_json_count / total, 2),
        "per_field_accuracy_pct": {
            k: round(100.0 * field_correct[k] / total, 2) for k in REQUIRED_KEYS
        },
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
    }
    return metrics, scored_rows


def build_error_analysis(
    base_rows: list[dict[str, Any]] | None,
    adapted_rows: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Extract every failure case from adapted (or base if adapted absent) with side-by-side context."""
    primary_rows = adapted_rows if adapted_rows is not None else base_rows
    if primary_rows is None:
        return []

    base_by_id = {
        row["record"]["id"]: row for row in (base_rows or [])
    }
    adapted_by_id = {
        row["record"]["id"]: row for row in (adapted_rows or [])
    }

    errors: list[dict[str, Any]] = []
    for row in primary_rows:
        rec = row["record"]
        rec_id = rec["id"]
        base_entry = base_by_id.get(rec_id)
        adapted_entry = adapted_by_id.get(rec_id)

        primary_score = row["score"]
        if not primary_score["exact_match"]:
            errors.append(
                {
                    "id": rec_id,
                    "family_id": rec.get("family_id"),
                    "input_text": rec["input_text"],
                    "target": rec["target"],
                    "base_output": base_entry["record"]["raw_output"] if base_entry else None,
                    "adapted_output": (
                        adapted_entry["record"]["raw_output"] if adapted_entry else None
                    ),
                    "failure_reason": primary_score["failure_reason"],
                }
            )
    return errors


def print_comparison_table(all_metrics: dict[str, dict[str, Any]]) -> None:
    print("\n=== Jargon Slayer SLM — Strict Evaluation Summary ===")
    header = (
        f"{'Model':<14} | {'Exact Match':>11} | {'Valid JSON':>10} | "
        + " | ".join(f"{k:>8}" for k in REQUIRED_KEYS)
    )
    print(header)
    print("-" * len(header))
    for name, m in all_metrics.items():
        fields_str = " | ".join(
            f"{m['per_field_accuracy_pct'][k]:>7.1f}%" for k in REQUIRED_KEYS
        )
        print(
            f"{name:<14} | {m['exact_match_pct']:>10.1f}% | "
            f"{m['valid_json_rate_pct']:>9.1f}% | {fields_str}"
        )


def evaluate_all(
    base_preds: Path = DEFAULT_BASE_PREDS,
    failed_preds: Path = DEFAULT_FAILED_PREDS,
    adapted_preds: Path = DEFAULT_ADAPTED_PREDS,
    metrics_out: Path = DEFAULT_METRICS_OUT,
    errors_out: Path = DEFAULT_ERRORS_OUT,
) -> dict[str, Any]:
    candidates = [
        ("base", base_preds),
        ("failed_run", failed_preds),
        ("final_adapted", adapted_preds),
    ]

    all_metrics: dict[str, dict[str, Any]] = {}
    scored_by_model: dict[str, list[dict[str, Any]]] = {}

    for label, path in candidates:
        if path.exists():
            metrics, scored = evaluate_file(path)
            all_metrics[label] = metrics
            scored_by_model[label] = scored

    if not all_metrics:
        raise FileNotFoundError(
            "No prediction files found. Run src/infer.py first to generate predictions."
        )

    errors = build_error_analysis(
        base_rows=scored_by_model.get("base"),
        adapted_rows=scored_by_model.get("final_adapted"),
    )

    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(all_metrics, indent=2) + "\n", encoding="utf-8")

    errors_out.parent.mkdir(parents=True, exist_ok=True)
    errors_out.write_text(json.dumps(errors, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print_comparison_table(all_metrics)
    print(f"\nSaved metrics -> {metrics_out}")
    print(f"Saved {len(errors)} failure cases -> {errors_out}")
    return all_metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Strict Exact Match evaluator for Jargon Slayer SLM.")
    parser.add_argument("--base_preds", type=Path, default=DEFAULT_BASE_PREDS)
    parser.add_argument("--failed_preds", type=Path, default=DEFAULT_FAILED_PREDS)
    parser.add_argument("--adapted_preds", type=Path, default=DEFAULT_ADAPTED_PREDS)
    parser.add_argument("--metrics_out", type=Path, default=DEFAULT_METRICS_OUT)
    parser.add_argument("--errors_out", type=Path, default=DEFAULT_ERRORS_OUT)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    evaluate_all(
        base_preds=args.base_preds,
        failed_preds=args.failed_preds,
        adapted_preds=args.adapted_preds,
        metrics_out=args.metrics_out,
        errors_out=args.errors_out,
    )


if __name__ == "__main__":
    main()
