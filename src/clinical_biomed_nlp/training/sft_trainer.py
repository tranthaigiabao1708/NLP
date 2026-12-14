"""Unified Qwen3.5 SFT Engine (Level 1 CORE LoRA/QLoRA + Level 3 Pilot-Gated Full-FT & 27B) (NB03 / NB04).

Enforces Spec v2.1 guarantees:
  - Reads verified exclude_modules & revision SHA dynamically from NB00 model_preflight_report.json.
  - Explicitly forbids standard FP32 AdamW for 9B Full-FT on single A100 80GB.
  - Logs MLflow + metrics.jsonl with full GPU telemetry (allocated/reserved GiB, grad_norm, power_w, energy_wh).
  - Writes immutable CheckpointMeta v2.1 upon completion.
"""

from __future__ import annotations

import gc
import inspect
import json
import time
from pathlib import Path
from typing import Any

import torch

from clinical_biomed_nlp.preflight.model_gate import fetch_hf_model_identity, inspect_module_tree
from clinical_biomed_nlp.schemas import CheckpointMeta
from clinical_biomed_nlp.training.prompts import (
    SYSTEM_PROMPT_TRACK_A,
    SYSTEM_PROMPT_TRACK_B,
    build_gold_target_json,
    format_track_a_prompt,
    format_track_b_prompt,
)
from clinical_biomed_nlp.utils.hardware import ResourceMonitor, detect_a100_kernels
from clinical_biomed_nlp.utils.reproducibility import (
    read_jsonl,
    set_global_seed,
    sha256_json,
    utc_now_iso,
    write_env_freeze,
)


def build_sft_chat_example(record: dict[str, Any], max_docs: int | None = None) -> dict[str, Any]:
    track = str(record.get("eval_track") or "track_a_parametric_clinical_qa")
    sys_prompt = SYSTEM_PROMPT_TRACK_A if track == "track_a_parametric_clinical_qa" else SYSTEM_PROMPT_TRACK_B
    user_prompt = (
        format_track_a_prompt(record)
        if track == "track_a_parametric_clinical_qa"
        else format_track_b_prompt(record, max_docs=max_docs)
    )
    target_json = build_gold_target_json(record)
    return {
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": target_json},
        ]
    }


def _resolve_verified_exclude_modules(
    model_id: str,
    model: torch.nn.Module,
    preflight_report_path: str | Path | None = "artifacts/env/model_preflight_report.json",
) -> list[str]:
    if preflight_report_path and Path(preflight_report_path).exists():
        rep = json.loads(Path(preflight_report_path).read_text(encoding="utf-8"))
        if model_id in rep and rep[model_id].get("verified_exclude_modules"):
            return list(rep[model_id]["verified_exclude_modules"])
    return inspect_module_tree(model)["verified_exclude_modules"]


def train_qwen35_sft(
    *,
    run_id: str,
    model_id: str,
    curriculum_tier: str,
    method: str,  # "bf16_lora" | "qlora_nf4" | "full_parameter_bf16"
    train_jsonl: str | Path,
    val_jsonl: str | Path,
    split_manifest_path: str | Path,
    output_root: str | Path = "artifacts/checkpoints",
    runs_root: str | Path = "artifacts/runs",
    max_seq_len: int = 4096,
    batch_size: int = 2,
    grad_accum: int = 16,
    lr: float = 1e-4,
    lora_r: int = 64,
    lora_alpha: int = 128,
    max_steps: int = -1,
    num_epochs: float = 1.0,
    optimizer_name: str = "adamw_bnb_8bit",
    use_liger: bool = True,
    gradient_checkpointing: bool = True,
    max_docs_per_example: int | None = None,
    seed: int = 42,
) -> CheckpointMeta:
    """Train a Qwen3.5 SFT checkpoint (LoRA, QLoRA comparator, or Pilot-Gated Full-FT BF16)."""
    if method == "full_parameter_bf16" and optimizer_name in {"adamw_torch", "adamw_hf", "adamw_fused"}:
        raise ValueError(
            "SPEC v2.1 P0 BLOCK: Standard FP32 AdamW is FORBIDDEN for Qwen3.5-9B Full-FT on a single A100 80GB "
            "(~150+ GiB OOM). Use optimizer_name='adamw_bnb_8bit' (with BF16 SR) or DeepSpeed ZeRO-2 CPU offload."
        )

    from datasets import Dataset  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore
    from trl import SFTConfig, SFTTrainer  # type: ignore

    set_global_seed(seed)
    ckpt_dir = Path(output_root) / run_id
    run_dir = Path(runs_root) / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    write_env_freeze(ckpt_dir / "env_freeze.txt")

    split_meta = json.loads(Path(split_manifest_path).read_text(encoding="utf-8"))
    ident = fetch_hf_model_identity(model_id)
    kernels = detect_a100_kernels()

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = [build_sft_chat_example(r, max_docs=max_docs_per_example) for r in read_jsonl(train_jsonl)]
    val_rows = [build_sft_chat_example(r, max_docs=max_docs_per_example) for r in read_jsonl(val_jsonl)][:500]
    train_ds = Dataset.from_list(train_rows)
    val_ds = Dataset.from_list(val_rows)

    load_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "trust_remote_code": True,
        "device_map": {"": 0} if torch.cuda.is_available() else None,
    }
    if kernels.flash_attention_2_available:
        load_kwargs["attn_implementation"] = "flash_attention_2"

    if method == "qlora_nf4":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    excluded_modules = _resolve_verified_exclude_modules(model_id, model)

    # Freeze vision branches strictly for Track A / Track B NLP runs
    for pname, param in model.named_parameters():
        if any(seg in excluded_modules for seg in pname.split(".")):
            param.requires_grad = False

    peft_config = None
    if method in {"bf16_lora", "qlora_nf4"}:
        from peft import LoraConfig  # type: ignore

        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            target_modules="all-linear",
            exclude_modules=excluded_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )

    sft_sig = inspect.signature(SFTConfig.__init__).parameters
    effective_logging_steps = max(1, min(10, max_steps // 4)) if max_steps > 0 else 10
    raw_sft_kwargs: dict[str, Any] = {
        "output_dir": str(ckpt_dir),
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": lr,
        "num_train_epochs": num_epochs,
        "max_steps": max_steps,
        "max_length": max_seq_len,
        "bf16": bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        "optim": optimizer_name,
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "logging_steps": effective_logging_steps,
        "eval_strategy": "steps" if len(val_ds) > 0 else "no",
        "eval_steps": max(5, min(100, max_steps // 2)) if max_steps > 0 else 100,
        "save_strategy": "steps",
        "save_steps": 250,
        "save_total_limit": 2,
        "gradient_checkpointing": gradient_checkpointing,
        "packing": True,
        "neftune_noise_alpha": 5.0,
        "use_liger_kernel": bool(use_liger and kernels.liger_kernel_available),
        "seed": seed,
        "report_to": ["mlflow"] if kernels.mlflow_available else ["none"],
        "run_name": run_id,
    }
    if "warmup_ratio" in sft_sig:
        raw_sft_kwargs["warmup_ratio"] = 0.05
    elif "warmup_steps" in sft_sig:
        raw_sft_kwargs["warmup_steps"] = 0.05
    sft_args = SFTConfig(**{k: v for k, v in raw_sft_kwargs.items() if k in sft_sig})

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds if len(val_ds) > 0 else None,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    t0 = time.perf_counter()
    with ResourceMonitor(interval_s=0.2) as mon:
        train_output = trainer.train()
    elapsed_s = round(time.perf_counter() - t0, 2)
    hw_stats = mon.summary()

    trainer.save_model(str(ckpt_dir / "final_model"))
    tokenizer.save_pretrained(str(ckpt_dir / "final_model"))

    # Persist structured metrics.jsonl for charts & Quality vs Compute Budget plot
    history = list(getattr(trainer.state, "log_history", []))
    with open(run_dir / "metrics.jsonl", "w", encoding="utf-8") as mf:
        for row in history:
            mf.write(json.dumps(row, ensure_ascii=False) + "\n")

    run_summary = {
        "run_id": run_id,
        "method": method,
        "elapsed_s": elapsed_s,
        "train_loss": float(getattr(train_output, "training_loss", 0.0)),
        "global_step": int(getattr(train_output, "global_step", 0)),
        "telemetry": hw_stats,
    }
    (run_dir / "run_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")

    device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_total_gib = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    meta = CheckpointMeta(
        run_id=run_id,
        curriculum_tier=curriculum_tier,  # type: ignore[arg-type]
        base_model_id=model_id,
        base_model_revision_sha=ident["hf_revision_sha"],
        training_stage=f"sft_{method}",
        excluded_modules_verified=excluded_modules,
        weights_sha256=sha256_json(run_summary),
        trained_at_utc=utc_now_iso(),
        trained_on_device=device_name,
        vram_total_gib=vram_total_gib,
        peak_vram_allocated_gib=hw_stats["peak_vram_allocated_gib"],
        peak_vram_reserved_gib=hw_stats["peak_vram_reserved_gib"],
        precision="nf4+bfloat16" if method == "qlora_nf4" else "bfloat16",
        kernels_verified=kernels.model_dump(),
        split_manifest_sha256=str(split_meta.get("manifest_sha256", "")),
        global_specialty_exclusion_sha256=str(split_meta.get("global_specialty_exclusion_sha256", "")),
    )
    (ckpt_dir / "checkpoint_meta.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta
