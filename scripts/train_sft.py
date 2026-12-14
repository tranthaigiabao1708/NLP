"""CLI backing NB03 (Core LoRA/QLoRA + Student Sensitivity) & NB04 (Pilot-Gated 9B Full-FT & 27B LoRA)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_biomed_nlp.training.sft_trainer import train_qwen35_sft


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Qwen3.5 SFT checkpoints (LoRA, QLoRA, or Pilot-Gated Full-FT).")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--tier", choices=["level1_core", "level2_advanced", "level3_research"], default="level1_core")
    parser.add_argument("--method", choices=["bf16_lora", "qlora_nf4", "full_parameter_bf16"], default="bf16_lora")
    parser.add_argument("--train-jsonl", default="artifacts/manifests/biomed_train_sft_v1.jsonl")
    parser.add_argument("--val-jsonl", default="artifacts/manifests/biomed_val_calib_v1.jsonl")
    parser.add_argument("--split-manifest", default="artifacts/manifests/biomed_split_v1.json")
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--optimizer", default="adamw_bnb_8bit")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    meta = train_qwen35_sft(
        run_id=args.run_id,
        model_id=args.model_id,
        curriculum_tier=args.tier,
        method=args.method,
        train_jsonl=args.train_jsonl,
        val_jsonl=args.val_jsonl,
        split_manifest_path=args.split_manifest,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        optimizer_name=args.optimizer,
        num_epochs=args.epochs,
        max_steps=args.max_steps,
        gradient_checkpointing=not args.no_grad_ckpt,
        max_docs_per_example=args.max_docs,
        seed=args.seed,
    )
    print(meta.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
