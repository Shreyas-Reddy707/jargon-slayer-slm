# Jargon Slayer SLM

Converting noisy Hinglish textile distributor WhatsApp messages into strict, schema-validated JSON records using a Small Language Model (SLM).

## Repository Structure

```text
jargon-slayer-slm/
├── adapter/              # LoRA / fine-tuned adapter artifacts
├── data/
│   ├── raw/              # Raw generated dataset (all_200.jsonl)
│   ├── splits/           # Isolated train (180) and unseen test (20) splits
│   └── schema.json       # Canonical JSON Schema exported from src/schema.py
├── results/              # Evaluation metrics, error analysis, benchmarks
├── src/
│   ├── schema.py         # Canonical Pydantic v2 schema
│   ├── generate_data.py  # Deterministic synthetic Hinglish generator (seed=42)
│   ├── build_splits.py   # Template-family isolated split builder + assertions
│   └── audit_labels.py   # Interactive CLI for human label verification
├── .gitignore
├── requirements.txt
└── README.md
```

## Quickstart (Phase 1: Data Pipeline)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 1. Export schema & generate 200 synthetic messages across 10 template families
python src/generate_data.py

# 2. Build isolated train (180) and test (20) splits with hard assertions
python src/build_splits.py

# 3. Audit test + hand_labeled train records interactively
python src/audit_labels.py
```

---

## Research & Experimentation Log

### Phase 1: Schema & Template-Family Isolated Dataset
- **Objective**: Define a strict 6-key JSON extraction schema and build a leak-free train/test split across 10 distinct Hinglish WhatsApp template families.
- **Methodology**:
  - Families `fam_01`–`fam_08` (180 records in `train.jsonl`: 30 `hand_labeled` + 150 `synthetic_checked`).
  - Families `fam_09`–`fam_10` (20 records in `test.jsonl`: 10 each, all `hand_labeled`), held out strictly for unseen template evaluation.
- **Status**: *In progress — awaiting human audit via `src/audit_labels.py`.*

### Phase 2: Baseline Evaluation (Zero-Shot / Few-Shot)
- *Placeholder: Record base SLM performance, JSON validity rate, and field-level F1 / exact match on `data/splits/test.jsonl`.*

### Phase 3: Fine-Tuning & Adapter Experiments
- *Placeholder: Record LoRA hyperparameters, training loss curves, and post-fine-tuning evaluation results.*

### Phase 4: Error Analysis & Ablations
- *Placeholder: Document failure modes (unit normalization, shorthand quantities, unseen phrasings) and ablations.*
