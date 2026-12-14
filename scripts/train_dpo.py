"""CLI backing NB05: Build Audited DPO Preferences, Run Exact-SFT-Ref DPO & Calibrate Abstention Gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_biomed_nlp.training.dpo_alignment import (
    build_audited_dpo_preferences,
    train_dpo_with_exact_sft_reference,
)
from clinical_biomed_nlp.utils.reproducibility import read_jsonl, set_global_seed


def main() -> int:
    parser = argparse.ArgumentParser(description="NB05 CLI: Audited DPO alignment with exact frozen SFT reference.")
    parser.add_argument("--run-id", default="qwen35_9b_sft_dpo_grounded")
    parser.add_argument("--sft-dir", default="artifacts/checkpoints/qwen35_9b_bf16_lora_core")
    parser.add_argument("--base-model-id", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--tier", choices=["level2_advanced", "level3_research"], default="level2_advanced")
    parser.add_argument("--ragbench-jsonl", default="datasets/ragbench_biomed.jsonl")
    parser.add_argument("--split-manifest", default="artifacts/manifests/biomed_split_v1.json")
    parser.add_argument("--max-pairs", type=int, default=5000)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-prompt-length", type=int, default=3072)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--rpo-alpha", type=float, default=0.5)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    rb_train = [r for r in read_jsonl(args.ragbench_jsonl) if r.get("origin_split") != "test"]
    pairs, pref_summary = build_audited_dpo_preferences(
        rb_train,
        max_pairs=args.max_pairs,
        output_pairs_jsonl="artifacts/manifests/dpo_preferences_audited_v1.jsonl",
        output_manual_audit_jsonl="artifacts/reports/dpo_preference_manual_audit_50.jsonl",
        seed=args.seed,
    )
    print("=== [NB05 STEP 1/2] Audited DPO Preference Summary ===")
    print(json.dumps(pref_summary, indent=2))
    if not pref_summary["initial_audit_gate"]["gate_passed"]:
        print("ABORT: Preference manual audit gate exceeded systematic defect threshold!", file=sys.stderr)
        return 1

    print("\n=== [NB05 STEP 2/2] Running Exact Merged-SFT-Ref DPO with Step-0 Parity Verification ===")
    meta = train_dpo_with_exact_sft_reference(
        run_id=args.run_id,
        sft_checkpoint_dir=args.sft_dir,
        base_model_id=args.base_model_id,
        curriculum_tier=args.tier,
        preference_pairs=pairs,
        split_manifest_path=args.split_manifest,
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        beta=args.beta,
        rpo_alpha=args.rpo_alpha,
        num_epochs=args.epochs,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    print(meta.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
