"""Interactive CLI tool for auditing test and hand_labeled train records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from schema import TextileExtraction

ROOT_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT_DIR / "data" / "splits" / "train.jsonl"
TEST_PATH = ROOT_DIR / "data" / "splits" / "test.jsonl"

TARGET_FIELDS = ("item", "quantity", "unit", "color", "urgency", "intent")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _save_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _parse_field_input(field: str, raw: str, current: Any) -> Any:
    stripped = raw.strip()
    if stripped == "":
        return current
    if stripped.lower() in {"null", "none"}:
        return None
    if field == "quantity":
        return stripped
    return stripped


def _edit_target(current_target: dict[str, Any]) -> dict[str, Any] | None:
    """Prompt for each field, validate with Pydantic, and return updated dict or None on cancel."""
    while True:
        candidate = dict(current_target)
        print("\nEdit fields (Enter = keep current, 'null' = set null):")
        for field in TARGET_FIELDS:
            cur_val = candidate.get(field)
            raw = input(f"  {field} [{json.dumps(cur_val)}]: ")
            candidate[field] = _parse_field_input(field, raw, cur_val)

        try:
            validated = TextileExtraction(**candidate).model_dump()
            return validated
        except ValidationError as exc:
            print(f"\n[Validation Error]\n{exc}")
            retry = input("Retry edit? [Y/n]: ").strip().lower()
            if retry == "n":
                return None


def _display_record(rec: dict[str, Any], index: int, total: int, split_name: str) -> None:
    verified = rec.get("verified_by_human", False)
    print("\n" + "=" * 72)
    print(
        f"[{index}/{total}] split={split_name} | id={rec['id']} | "
        f"family={rec['family_id']} | source={rec['label_source']} | "
        f"verified={verified}"
    )
    print("-" * 72)
    print(f"INPUT : {rec['input_text']}")
    print("TARGET:")
    print(json.dumps(rec["target"], indent=2, ensure_ascii=False))
    print("-" * 72)


def run_audit(include_verified: bool = False, split_filter: str = "both") -> None:
    train_records = _load_jsonl(TRAIN_PATH)
    test_records = _load_jsonl(TEST_PATH)

    audit_queue: list[tuple[str, Path, list[dict[str, Any]], dict[str, Any]]] = []

    if split_filter in {"both", "test"}:
        for rec in test_records:
            if include_verified or not rec.get("verified_by_human", False):
                audit_queue.append(("test", TEST_PATH, test_records, rec))

    if split_filter in {"both", "train"}:
        for rec in train_records:
            if rec.get("label_source") == "hand_labeled":
                if include_verified or not rec.get("verified_by_human", False):
                    audit_queue.append(("train", TRAIN_PATH, train_records, rec))

    total_scope = len(test_records) + sum(
        1 for r in train_records if r.get("label_source") == "hand_labeled"
    )
    already_verified = sum(1 for r in test_records if r.get("verified_by_human", False)) + sum(
        1
        for r in train_records
        if r.get("label_source") == "hand_labeled" and r.get("verified_by_human", False)
    )

    print(
        f"Audit Scope: {total_scope} records (20 test + 30 hand_labeled train) | "
        f"Already verified: {already_verified} | Remaining: {len(audit_queue)}"
    )

    if not audit_queue:
        print("All target records are already verified_by_human=true. Use --all to re-audit.")
        return

    for idx, (split_name, path, full_records, rec) in enumerate(audit_queue, start=1):
        _display_record(rec, idx, len(audit_queue), split_name)
        while True:
            action = input("[Enter/a] Accept & Verify | [e] Edit | [s] Skip | [q] Quit: ").strip().lower()
            if action in {"", "a"}:
                rec["target"] = TextileExtraction(**rec["target"]).model_dump()
                rec["verified_by_human"] = True
                _save_jsonl(path, full_records)
                print(f"Saved {rec['id']} (verified_by_human=true).")
                break
            if action == "e":
                updated = _edit_target(rec["target"])
                if updated is not None:
                    rec["target"] = updated
                    rec["verified_by_human"] = True
                    _save_jsonl(path, full_records)
                    print(f"Updated & saved {rec['id']} (verified_by_human=true).")
                    break
            elif action == "s":
                print(f"Skipped {rec['id']}.")
                break
            elif action == "q":
                print("Exiting audit session. Progress saved.")
                return
            else:
                print("Invalid choice. Use Enter/a, e, s, or q.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit test and hand_labeled train records.")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Include records already marked verified_by_human=true.",
    )
    parser.add_argument(
        "--split",
        choices=["both", "test", "train"],
        default="both",
        help="Which split to audit (default: both).",
    )
    args = parser.parse_args()
    run_audit(include_verified=args.all, split_filter=args.split)


if __name__ == "__main__":
    main()
