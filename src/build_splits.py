"""Build template-family isolated train/test splits with strict validation assertions."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from schema import TextileExtraction

SEED = 42
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT_DIR / "data" / "raw" / "all_200.jsonl"
TRAIN_PATH = ROOT_DIR / "data" / "splits" / "train.jsonl"
TEST_PATH = ROOT_DIR / "data" / "splits" / "test.jsonl"

TRAIN_FAMILIES = {f"fam_{i:02d}" for i in range(1, 9)}
TEST_FAMILIES = {"fam_09", "fam_10"}
TRAIN_HAND_LABELED_TARGET = 30


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_num, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            if not isinstance(rec, dict):
                raise ValueError(f"Line {line_num} in {path} is not a JSON object")
            records.append(rec)
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _select_stratified_ids(
    train_records: list[dict[str, Any]], total_to_select: int, seed: int
) -> set[str]:
    """Select `total_to_select` record IDs stratified evenly across fam_01..fam_08."""
    rng = random.Random(seed)
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in train_records:
        by_family[rec["family_id"]].append(rec)

    families = sorted(by_family.keys())
    base_quota = total_to_select // len(families)
    remainder = total_to_select % len(families)

    # Deterministically pick which families get +1 when 30 % 8 != 0
    bonus_families = set(rng.sample(families, remainder))

    selected_ids: set[str] = set()
    for fam in families:
        quota = base_quota + (1 if fam in bonus_families else 0)
        chosen = rng.sample(by_family[fam], quota)
        for rec in chosen:
            selected_ids.add(rec["id"])

    return selected_ids


def build_splits(
    raw_path: Path = RAW_PATH,
    train_path: Path = TRAIN_PATH,
    test_path: Path = TEST_PATH,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read raw dataset, assign label_source, enforce assertions, and write splits."""
    all_records = _load_jsonl(raw_path)
    assert len(all_records) == 200, f"Expected 200 raw records, found {len(all_records)}"

    # Validate 100% of records against canonical Pydantic v2 schema
    for rec in all_records:
        validated = TextileExtraction(**rec["target"]).model_dump()
        rec["target"] = validated

    train_records = [dict(r) for r in all_records if r["family_id"] in TRAIN_FAMILIES]
    test_records = [dict(r) for r in all_records if r["family_id"] in TEST_FAMILIES]

    hand_labeled_ids = _select_stratified_ids(
        train_records, TRAIN_HAND_LABELED_TARGET, seed=seed
    )

    for rec in train_records:
        rec["label_source"] = (
            "hand_labeled" if rec["id"] in hand_labeled_ids else "synthetic_checked"
        )

    for rec in test_records:
        rec["label_source"] = "hand_labeled"

    # Hard assertions
    train_fams = {r["family_id"] for r in train_records}
    test_fams = {r["family_id"] for r in test_records}
    overlap = train_fams & test_fams
    assert not overlap, f"Template-family leakage detected: {overlap}"
    assert train_fams == TRAIN_FAMILIES, f"Unexpected train families: {train_fams}"
    assert test_fams == TEST_FAMILIES, f"Unexpected test families: {test_fams}"

    assert len(train_records) == 180, f"Expected 180 train records, got {len(train_records)}"
    assert len(test_records) == 20, f"Expected 20 test records, got {len(test_records)}"

    train_label_counts = Counter(r["label_source"] for r in train_records)
    test_label_counts = Counter(r["label_source"] for r in test_records)
    assert train_label_counts["hand_labeled"] == 30, (
        f"Expected 30 hand_labeled in train, got {train_label_counts['hand_labeled']}"
    )
    assert train_label_counts["synthetic_checked"] == 150, (
        f"Expected 150 synthetic_checked in train, got {train_label_counts['synthetic_checked']}"
    )
    assert test_label_counts["hand_labeled"] == 20, (
        f"Expected 20 hand_labeled in test, got {test_label_counts['hand_labeled']}"
    )

    test_fam_counts = Counter(r["family_id"] for r in test_records)
    assert test_fam_counts["fam_09"] == 10 and test_fam_counts["fam_10"] == 10, (
        f"Expected 10 each in fam_09/fam_10, got {dict(test_fam_counts)}"
    )

    _write_jsonl(train_path, train_records)
    _write_jsonl(test_path, test_records)
    return train_records, test_records


def print_summary(train_records: list[dict[str, Any]], test_records: list[dict[str, Any]]) -> None:
    """Print distribution tables and sample records."""
    all_records = train_records + test_records
    print("\n=== Split Verification Passed ===")
    print(f"Train: {len(train_records)} records -> {TRAIN_PATH}")
    print(f"Test : {len(test_records)} records -> {TEST_PATH}")

    print("\n--- Counts by family_id & split_pool ---")
    fam_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for rec in all_records:
        fam_counts[rec["family_id"]][rec["split_pool"]] += 1
    for fam in sorted(fam_counts):
        pools = dict(fam_counts[fam])
        print(f"  {fam}: {sum(pools.values()):>3}  {pools}")

    print("\n--- Counts by intent ---")
    intent_counts = Counter(r["target"]["intent"] for r in all_records)
    for intent, cnt in sorted(intent_counts.items()):
        print(f"  {intent:<12}: {cnt:>3}")

    print("\n--- Counts by label_source ---")
    print(f"  train: {dict(Counter(r['label_source'] for r in train_records))}")
    print(f"  test : {dict(Counter(r['label_source'] for r in test_records))}")


def main() -> None:
    train_records, test_records = build_splits()
    print_summary(train_records, test_records)


if __name__ == "__main__":
    main()
