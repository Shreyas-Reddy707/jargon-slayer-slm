# Jargon Slayer SLM

Converting noisy Hinglish textile distributor WhatsApp messages into strict, schema-validated JSON records using a fine-tuned Small Language Model (`Qwen/Qwen2.5-1.5B-Instruct` + LoRA).

> **Headline Result (Unseen Test Split, n=20):** **0.0% → 100.0% Valid JSON** | **0.0% → 55.0% Strict Exact Match** | **100.0% `unit` & `urgency` accuracy**

---

## Research & Experimentation Log

### 1. GPU & Stack
- **Hardware:** Google Colab Tesla T4 GPU (`14.56 GB` VRAM), CUDA `13.0`, `fp16=True`, `bf16=False`, `seed=42`.
- **Software Versions:** Python `3.13.16`, `torch 2.14.1+cu130`, `transformers 5.24.1`, `peft 0.22.0`, `trl 1.19.0`, `datasets 5.0.1`, `pydantic v2`.

**Reproducible CLI Commands:**

```bash
# 1. Generate 200 deterministic Hinglish records & export canonical JSON Schema
python src/generate_data.py

# 2. Build template-family isolated train (180) and test (20) splits
python src/build_splits.py

# 3. Baseline inference (unmodified base model, greedy decoding)
python src/infer.py \
  --model_id Qwen/Qwen2.5-1.5B-Instruct \
  --adapter_path None \
  --input_file data/splits/test.jsonl \
  --output_file results/base_predictions.jsonl

# 4. Failed Run (under-parameterized LoRA) + inference
python src/train.py --run_mode failed_run
python src/infer.py \
  --model_id Qwen/Qwen2.5-1.5B-Instruct \
  --adapter_path adapter/failed_run \
  --input_file data/splits/test.jsonl \
  --output_file results/failed_run_predictions.jsonl

# 5. Final LoRA Run (all 7 linear projections) + inference
python src/train.py --run_mode final_run
python src/infer.py \
  --model_id Qwen/Qwen2.5-1.5B-Instruct \
  --adapter_path adapter/final \
  --input_file data/splits/test.jsonl \
  --output_file results/adapted_predictions.jsonl

# 6. Strict zero-leniency Exact Match evaluation & error analysis
python src/evaluate.py

# 7. Side-by-side live demo on an unseen message
python src/infer.py --demo_text "bhai 400 mtr navy blue rayon urgent bhej dena"
```

### 2. Dataset & Leakage Prevention
- **Deterministic Generation & Canonical Schema:** [`src/generate_data.py`](src/generate_data.py) (`seed=42`) generates 200 noisy Hinglish textile WhatsApp messages into [`data/raw/all_200.jsonl`](data/raw/all_200.jsonl), validated against the canonical 6-key Pydantic v2 schema in [`src/schema.py`](src/schema.py) and [`data/schema.json`](data/schema.json) (`item`, `quantity`, `unit`, `color`, `urgency`, `intent`).
- **Template-Family Isolation:** [`src/build_splits.py`](src/build_splits.py) enforces zero template-family overlap between splits:
  - [`data/splits/train.jsonl`](data/splits/train.jsonl) (**180 records**): `fam_01`–`fam_08` only (**30** `hand_labeled` human-audited + **150** `synthetic_checked`).
  - [`data/splits/test.jsonl`](data/splits/test.jsonl) (**20 records**): held-out `fam_09`–`fam_10` only (**10** each, all **20** `hand_labeled`).
- **Human Verification:** All 20 test records and 30 stratified training records were manually inspected and stamped `"verified_by_human": true` via [`src/audit_labels.py`](src/audit_labels.py), verifying shorthand expansion (e.g., `"1kmtr"` → `quantity: 1000`, `unit: "meters"` in `msg_070`), the `quantity is None -> unit is None` invariant, and urgency keyword rules (`"kal tak"`, `"kl tk"`, `"aaj hi"`, `"urgent"`, `"jaldi"`, `"asap"`, `"turant"`).

### 3. Model Choice & LoRA Adaptation
- **Base Checkpoint:** `Qwen/Qwen2.5-1.5B-Instruct` (Apache 2.0 license, `1.54B` parameters), selected for strong Romanized Hindi-English subword tokenization and comfortable `fp16` memory footprint on a 14.56 GB T4 GPU.
- **Method & Updated Weights ([`results/final_run_train_log.json`](results/final_run_train_log.json)):**
  - LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) applied across all 7 linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), updating **`18,464,768`** of **`1,562,179,072`** parameters (**`1.182%`**).
  - Trained for **`3`** epochs (**`36`** optimizer steps, effective batch size `16`, cosine LR schedule peaking at `2e-4`, `219.8s` total runtime), reducing logged training loss from `2.477` (step 5) to `0.143` (step 35) and reaching **`97.73%`** mean token accuracy (`0.97726`).

### 4. Failed Runs & Fixes
- **Failure 1 (`trl 1.19.0` API breaking change):** `SFTConfig` rejected `warmup_ratio` with a `TypeError`. Fixed in [`src/train.py`](src/train.py) by inspecting `inspect.signature(SFTConfig.__init__)` at runtime and dynamically mapping `warmup_ratio > 0` to `warmup_steps=5` when `warmup_ratio` is unsupported.
- **Failure 2 (Under-parameterized LoRA — [`results/failed_run_train_log.json`](results/failed_run_train_log.json)):** Training with `r=4`, `lora_alpha=8`, `target_modules=["q_proj"]` only (`344,064` trainable params, `0.0223%`), `lr=1e-5`, `1` epoch (`train_loss: 2.633`) scored **`0.0%` Exact Match (`0.0%` Valid JSON)** because the low-capacity update could not suppress ```` ```json ```` markdown code fences. Expanding LoRA to all 7 linear projections at `r=16`, `lr=2e-4`, `3` epochs raised Valid JSON Rate to **`100.0%`** and Exact Match to **`55.0%`**.

### 5. Evaluation & Remaining Errors
Zero-leniency `json.loads(raw_output.strip())` evaluation on the 20 held-out `fam_09`–`fam_10` test messages ([`results/metrics.json`](results/metrics.json)):

| Model | Exact Match | Valid JSON | `item` | `quantity` | `unit` | `color` | `urgency` | `intent` | Artifacts |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Base (`Qwen2.5-1.5B-Instruct`)** | **0.0%** (0/20) | **0.0%** (0/20) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | [`base_predictions.jsonl`](results/base_predictions.jsonl) |
| **Failed Run (`r=4`, `q_proj`)** | **0.0%** (0/20) | **0.0%** (0/20) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | [`failed_run_predictions.jsonl`](results/failed_run_predictions.jsonl) |
| **Final Adapted (`r=16`, 7-proj)** | **55.0%** (11/20) | **100.0%** (20/20) | **95.0%** | **95.0%** | **100.0%** | **80.0%** | **100.0%** | **80.0%** | [`adapted_predictions.jsonl`](results/adapted_predictions.jsonl) \| [`error_analysis.json`](results/error_analysis.json) |

**Concrete Error Trace (`msg_181` in [`results/error_analysis.json`](results/error_analysis.json)):**
- **Input (`fam_09`):** `"rate batao sky blue wale muslin ka, approx 300 kilo lena hai aaj hi"`
- **Expected Target:**
  ```json
  {"item": "muslin", "quantity": 300, "unit": "kg", "color": "sky blue", "urgency": "urgent", "intent": "price_check"}
  ```
- **Base Output:** Wrapped in ```` ```json ```` fences (failing strict JSON parse) and misclassified `"urgency": "standard"` and `"intent": "order"`.
- **Adapted Output:**
  ```json
  {"item": "muslin", "quantity": 300, "unit": "kg", "color": "blue", "urgency": "urgent", "intent": "price_check"}
  ```
  Fixed raw JSON formatting, `"urgency": "urgent"`, and `"intent": "price_check"`, while truncating compound color `"sky blue"` → `"blue"`.

### 6. AI Assistance Disclosure
- **AI-Assisted (Gemini):** Boilerplate scaffolding for [`src/schema.py`](src/schema.py), [`src/generate_data.py`](src/generate_data.py), [`src/train.py`](src/train.py), [`src/infer.py`](src/infer.py), [`src/evaluate.py`](src/evaluate.py), [`notebooks/colab_pipeline.ipynb`](notebooks/colab_pipeline.ipynb), and the `trl 1.19.0` `SFTConfig` signature compatibility patch.
- **Human-Owned Decisions & Verified Evidence:** Canonical 6-key schema design and `quantity`/`unit`/`null` invariants, template-family split isolation (`fam_01`–`fam_08` train vs. unseen `fam_09`–`fam_10` test), manual label auditing of all 20 test and 30 training records via [`src/audit_labels.py`](src/audit_labels.py) (including shorthand normalization such as `msg_070`), zero-leniency evaluation rules, and verification of all committed Colab run logs and metrics.

---

## Quickstart & Repository Map

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

```text
jargon-slayer-slm/
├── adapter/                          # Final LoRA adapter weights & tokenizer (mirrored from adapter/final)
├── data/
│   ├── raw/all_200.jsonl             # 200 deterministic synthetic Hinglish messages
│   ├── splits/
│   │   ├── train.jsonl               # 180 training records (fam_01..fam_08)
│   │   └── test.jsonl                # 20 unseen-family test records (fam_09..fam_10)
│   └── schema.json                   # Canonical 6-key JSON Schema
├── notebooks/
│   └── colab_pipeline.ipynb          # End-to-end Google Colab T4 runner
├── results/
│   ├── base_predictions.jsonl
│   ├── failed_run_predictions.jsonl
│   ├── adapted_predictions.jsonl
│   ├── failed_run_train_log.json
│   ├── final_run_train_log.json
│   ├── metrics.json
│   └── error_analysis.json
├── src/
│   ├── schema.py                     # Canonical Pydantic v2 schema
│   ├── prompts.py                    # Shared SYSTEM_PROMPT & chat template helper
│   ├── generate_data.py              # Deterministic dataset generator (seed=42)
│   ├── build_splits.py               # Template-family isolated split builder + assertions
│   ├── audit_labels.py               # Interactive CLI for human label verification
│   ├── train.py                      # LoRA fine-tuning (failed_run / final_run)
│   ├── infer.py                      # Deterministic batch & side-by-side demo inference
│   └── evaluate.py                   # Zero-leniency Exact Match scorer & error analyzer
├── .gitignore
├── requirements.txt
└── README.md
```
