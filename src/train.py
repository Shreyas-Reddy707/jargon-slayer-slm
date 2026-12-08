"""LoRA fine-tuning script for Jargon Slayer SLM (Colab T4 optimized)."""

from __future__ import annotations

import argparse
import inspect
import json
import platform
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from prompts import build_chat_messages

SEED = 42
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_TRAIN_FILE = Path("data/splits/train.jsonl")


@dataclass(frozen=True)
class RunPreset:
    name: str
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    target_modules: list[str]
    learning_rate: float
    num_train_epochs: int
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    lr_scheduler_type: str
    warmup_ratio: float
    output_adapter_dir: Path
    mirror_to_root_adapter: bool
    log_file: Path


RUN_PRESETS: dict[str, RunPreset] = {
    "failed_run": RunPreset(
        name="failed_run",
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=["q_proj"],
        learning_rate=1e-5,
        num_train_epochs=1,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        lr_scheduler_type="linear",
        warmup_ratio=0.0,
        output_adapter_dir=Path("adapter/failed_run"),
        mirror_to_root_adapter=False,
        log_file=Path("results/failed_run_train_log.json"),
    ),
    "final_run": RunPreset(
        name="final_run",
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        learning_rate=2e-4,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        output_adapter_dir=Path("adapter/final"),
        mirror_to_root_adapter=True,
        log_file=Path("results/final_run_train_log.json"),
    ),
}


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_formatted_dataset(train_file: Path, tokenizer: Any) -> Any:
    from datasets import Dataset

    if not train_file.exists():
        raise FileNotFoundError(f"Training file not found: {train_file}")

    rows: list[dict[str, str]] = []
    for line in train_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        target_json = json.dumps(rec["target"], ensure_ascii=False)
        messages = build_chat_messages(rec["input_text"], target_json=target_json)
        formatted_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )
        rows.append({"text": formatted_text})

    return Dataset.from_list(rows)


def _mirror_adapter_to_root(source_dir: Path, root_dir: Path = Path("adapter")) -> list[str]:
    """Copy clean adapter artifacts into adapter/ root for direct reviewer loading."""
    root_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for item in source_dir.iterdir():
        if item.is_file():
            dest = root_dir / item.name
            shutil.copy2(item, dest)
            copied.append(item.name)
    return sorted(copied)


def _collect_env_info() -> dict[str, Any]:
    import datasets
    import peft
    import torch
    import transformers
    import trl

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "trl": trl.__version__,
        "datasets": datasets.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
    }


def train(model_id: str, train_file: Path, preset: RunPreset, seed: int = SEED) -> None:
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    _set_seed(seed)
    use_cuda = torch.cuda.is_available()

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if use_cuda else torch.float32,
        device_map="auto" if use_cuda else None,
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=preset.lora_r,
        lora_alpha=preset.lora_alpha,
        lora_dropout=preset.lora_dropout,
        target_modules=preset.target_modules,
        bias="none",
    )
    peft_model = get_peft_model(model, lora_config)
    peft_model.print_trainable_parameters()
    trainable_params, total_params = peft_model.get_nb_trainable_parameters()

    dataset = _load_formatted_dataset(train_file, tokenizer)

    checkpoint_dir = Path("results") / f"checkpoints_{preset.name}"
    sft_kwargs: dict[str, Any] = {
        "output_dir": str(checkpoint_dir),
        "num_train_epochs": preset.num_train_epochs,
        "per_device_train_batch_size": preset.per_device_train_batch_size,
        "gradient_accumulation_steps": preset.gradient_accumulation_steps,
        "learning_rate": preset.learning_rate,
        "lr_scheduler_type": preset.lr_scheduler_type,
        "warmup_ratio": preset.warmup_ratio,
        "logging_steps": 5,
        "save_strategy": "no",
        "fp16": use_cuda,
        "bf16": False,
        "seed": seed,
        "report_to": "none",
    }

    sft_sig = inspect.signature(SFTConfig.__init__).parameters
    if "dataset_text_field" in sft_sig:
        sft_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in sft_sig:
        sft_kwargs["max_seq_length"] = 512
    elif "max_length" in sft_sig:
        sft_kwargs["max_length"] = 512

    
    # Dynamic parameter alignment for SFTConfig
    import inspect as _inspect
    from trl import SFTConfig
    sig = _inspect.signature(SFTConfig.__init__)
    valid_params = sig.parameters.keys()
    
    # Map or remove invalid arguments
    if 'warmup_ratio' not in valid_params:
        ratio = sft_kwargs.pop('warmup_ratio', 0.0)
        if 'warmup_steps' in valid_params and ratio > 0:
            sft_kwargs['warmup_steps'] = 5  # default steps replacement for warmups
        elif 'warmup_steps' in valid_params:
            sft_kwargs['warmup_steps'] = 0
            
    sft_config = SFTConfig(**sft_kwargs)


    trainer_sig = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": peft_model,
        "args": sft_config,
        "train_dataset": dataset,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    train_result = trainer.train()

    preset.output_adapter_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(preset.output_adapter_dir))
    tokenizer.save_pretrained(str(preset.output_adapter_dir))

    mirrored_files: list[str] = []
    if preset.mirror_to_root_adapter:
        mirrored_files = _mirror_adapter_to_root(preset.output_adapter_dir, Path("adapter"))

    preset.log_file.parent.mkdir(parents=True, exist_ok=True)
    log_payload = {
        "run_mode": preset.name,
        "model_id": model_id,
        "train_file": str(train_file),
        "num_train_examples": len(dataset),
        "seed": seed,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / total_params, 4),
        "hyperparameters": {
            k: str(v) if isinstance(v, Path) else v
            for k, v in asdict(preset).items()
        },
        "train_metrics": train_result.metrics,
        "log_history": trainer.state.log_history,
        "mirrored_root_adapter_files": mirrored_files,
        "environment": _collect_env_info(),
    }
    preset.log_file.write_text(json.dumps(log_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved adapter -> {preset.output_adapter_dir}")
    if mirrored_files:
        print(f"Mirrored {len(mirrored_files)} files -> adapter/")
    print(f"Saved train log -> {preset.log_file}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for Jargon Slayer SLM.")
    parser.add_argument(
        "--run_mode",
        choices=sorted(RUN_PRESETS.keys()),
        required=True,
        help="Training preset: 'failed_run' (under-parameterized) or 'final_run' (full LoRA).",
    )
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--train_file", type=Path, default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    preset = RUN_PRESETS[args.run_mode]
    train(model_id=args.model_id, train_file=args.train_file, preset=preset, seed=args.seed)


if __name__ == "__main__":
    main()
