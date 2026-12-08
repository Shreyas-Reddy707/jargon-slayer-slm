"""Deterministic inference script for Base, LoRA-adapted, and Demo modes."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from prompts import build_chat_messages
from schema import TextileExtraction

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_ADAPTER_PATH = "adapter/final"
MAX_NEW_TOKENS = 160


def _normalize_adapter_arg(adapter_path: str | None) -> str | None:
    if adapter_path is None:
        return None
    cleaned = adapter_path.strip()
    if cleaned == "" or cleaned.lower() == "none":
        return None
    return cleaned


def _load_model_and_tokenizer(model_id: str, adapter_path: str | None = None) -> tuple[Any, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )

    if adapter_path is not None:
        adapter_dir = Path(adapter_path)
        if not adapter_dir.exists():
            raise FileNotFoundError(f"Adapter path not found: {adapter_dir}")
        model = PeftModel.from_pretrained(model, str(adapter_dir))

    model.eval()
    return model, tokenizer


def _generate_one(model: Any, tokenizer: Any, input_text: str) -> tuple[str, float]:
    import torch

    messages = build_chat_messages(input_text)
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    start = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            do_sample=False,
            temperature=None,
            top_p=None,
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=tokenizer.pad_token_id,
        )
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    generated_ids = output_ids[0][input_len:]
    raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return raw_output, latency_ms


def _check_schema_status(raw_output: str) -> tuple[bool, str]:
    try:
        parsed = json.loads(raw_output.strip())
    except json.JSONDecodeError as exc:
        return False, f"INVALID_JSON ({exc.msg})"

    if not isinstance(parsed, dict):
        return False, f"NOT_A_DICT ({type(parsed).__name__})"

    try:
        TextileExtraction(**parsed)
    except Exception as exc:
        return False, f"SCHEMA_ERROR ({exc})"

    return True, "VALID_SCHEMA"


def run_batch(
    model_id: str,
    adapter_path: str | None,
    input_file: Path,
    output_file: Path,
) -> None:
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    records = [
        json.loads(line)
        for line in input_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    model, tokenizer = _load_model_and_tokenizer(model_id, adapter_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for idx, rec in enumerate(records, start=1):
        raw_output, latency_ms = _generate_one(model, tokenizer, rec["input_text"])
        row = {
            "id": rec["id"],
            "family_id": rec.get("family_id"),
            "input_text": rec["input_text"],
            "target": rec["target"],
            "raw_output": raw_output,
            "latency_ms": latency_ms,
        }
        results.append(row)
        print(f"[{idx}/{len(records)}] {rec['id']} ({latency_ms} ms)")

    with output_file.open("w", encoding="utf-8") as fh:
        for row in results:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved {len(results)} predictions -> {output_file}")


def run_demo(model_id: str, adapter_path: str | None, demo_text: str) -> None:
    resolved_adapter = adapter_path
    if resolved_adapter is None:
        if Path(DEFAULT_ADAPTER_PATH).exists():
            resolved_adapter = DEFAULT_ADAPTER_PATH
        elif Path("adapter").exists():
            resolved_adapter = "adapter"
        else:
            raise FileNotFoundError(
                "No adapter found at 'adapter/final' or 'adapter/'. Pass --adapter_path explicitly."
            )

    print("=" * 72)
    print(f"DEMO INPUT: {demo_text}")
    print("=" * 72)

    base_model, base_tok = _load_model_and_tokenizer(model_id, adapter_path=None)
    base_raw, base_ms = _generate_one(base_model, base_tok, demo_text)
    base_ok, base_status = _check_schema_status(base_raw)
    del base_model

    adapted_model, adapted_tok = _load_model_and_tokenizer(model_id, adapter_path=resolved_adapter)
    adapted_raw, adapted_ms = _generate_one(adapted_model, adapted_tok, demo_text)
    adapted_ok, adapted_status = _check_schema_status(adapted_raw)

    print(f"\n[1] BASE MODEL ({model_id}) | {base_ms} ms | {base_status} (valid={base_ok})")
    print(base_raw)
    print(
        f"\n[2] ADAPTED MODEL ({resolved_adapter}) | {adapted_ms} ms | "
        f"{adapted_status} (valid={adapted_ok})"
    )
    print(adapted_raw)
    print("=" * 72)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run deterministic inference for Jargon Slayer SLM.")
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--adapter_path",
        type=str,
        default=None,
        help="Path to PEFT adapter directory, or 'None' for unmodified base model.",
    )
    parser.add_argument("--input_file", type=Path, default=None, help="Input JSONL file for batch mode.")
    parser.add_argument("--output_file", type=Path, default=None, help="Output JSONL file for batch mode.")
    parser.add_argument(
        "--demo_text",
        type=str,
        default=None,
        help="Single Hinglish message for side-by-side Base vs Adapted demo.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    adapter_path = _normalize_adapter_arg(args.adapter_path)

    if args.demo_text is not None:
        run_demo(args.model_id, adapter_path, args.demo_text)
        return

    if args.input_file is None or args.output_file is None:
        parser.error("Batch mode requires both --input_file and --output_file (or pass --demo_text).")

    run_batch(args.model_id, adapter_path, args.input_file, args.output_file)


if __name__ == "__main__":
    main()
