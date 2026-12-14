"""CLI backing NB06: Official Single-Pass Dual-Track Locked Test Evaluation, Ablation A0-A6 & Holm-Bonferroni CI."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_biomed_nlp.data.anti_leakage import load_evaluation_split
from clinical_biomed_nlp.evaluation.metrics import (
    aggregate_ablation_a0_a6_summary,
    evaluate_dual_track_predictions,
)
from clinical_biomed_nlp.training.prompts import (
    SYSTEM_PROMPT_TRACK_A,
    SYSTEM_PROMPT_TRACK_B,
    format_track_a_prompt,
    format_track_b_prompt,
    parse_clinical_json_output,
    render_chat_prompt,
)
from clinical_biomed_nlp.utils.reproducibility import set_global_seed


def _generate_predictions_hf(
    *,
    base_model_id: str,
    checkpoint_dir: str | Path | None,
    cases: list[dict[str, Any]],
    max_new_tokens: int = 512,
    batch_size: int = 8,
) -> dict[str, dict[str, Any]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    ckpt_root = Path(checkpoint_dir) if checkpoint_dir else None
    final_dir = (ckpt_root / "final_model") if ckpt_root else None
    merged_ref_dir = (ckpt_root / "merged_sft_reference") if ckpt_root else None

    # Resolve exact weight loading path across all checkpoint types:
    #   1) A0 Base Zero-Shot: checkpoint_dir is None -> load base_model_id
    #   2) Full-FT (no adapter_config.json): load final_model directly as full weights
    #   3) SFT + DPO (merged_sft_reference exists + adapter_config.json): load merged_sft_reference + DPO LoRA
    #   4) Standard SFT LoRA / QLoRA: load base_model_id + SFT LoRA
    if final_dir and final_dir.exists() and not (final_dir / "adapter_config.json").exists():
        model_source = str(final_dir)
        adapter_to_attach: Path | None = None
    elif merged_ref_dir and merged_ref_dir.exists() and final_dir and (final_dir / "adapter_config.json").exists():
        model_source = str(merged_ref_dir)
        adapter_to_attach = final_dir
    else:
        model_source = base_model_id
        adapter_to_attach = final_dir if (final_dir and (final_dir / "adapter_config.json").exists()) else None

    tok = AutoTokenizer.from_pretrained(model_source, padding_side="left", trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_source, torch_dtype=dtype, device_map={"": 0} if dev == "cuda" else None, trust_remote_code=True
    )
    if adapter_to_attach is not None:
        from peft import PeftModel  # type: ignore

        model = PeftModel.from_pretrained(model, str(adapter_to_attach))
    model.eval()

    preds: dict[str, dict[str, Any]] = {}
    prompts: list[str] = []
    for c in cases:
        track = str(c.get("eval_track") or "track_a_parametric_clinical_qa")
        sys_p = SYSTEM_PROMPT_TRACK_A if track == "track_a_parametric_clinical_qa" else SYSTEM_PROMPT_TRACK_B
        usr_p = format_track_a_prompt(c) if track == "track_a_parametric_clinical_qa" else format_track_b_prompt(c)
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
        prompts.append(render_chat_prompt(tok, msgs, add_generation_prompt=True, enable_thinking=False))

    with torch.no_grad():
        for i in range(0, len(cases), batch_size):
            b_cases = cases[i : i + batch_size]
            b_prompts = prompts[i : i + batch_size]
            enc = tok(b_prompts, padding=True, truncation=True, max_length=8192, return_tensors="pt").to(dev)
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
            prompt_len = enc["input_ids"].shape[1]
            for c, seq in zip(b_cases, gen):
                raw = tok.decode(seq[prompt_len:], skip_special_tokens=True)
                track = str(c.get("eval_track") or "track_a_parametric_clinical_qa")
                parsed, ok, err = parse_clinical_json_output(raw, expected_track=track)
                preds[str(c["case_id"])] = {
                    "raw_text": raw,
                    "json_schema_valid": ok,
                    "parse_error": err,
                    "model_output": parsed.model_dump() if parsed else {},
                }

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return preds


def main() -> int:
    parser = argparse.ArgumentParser(description="NB06 CLI: Single-pass Dual-Track Locked Test evaluation & Ablation A0-A6.")
    parser.add_argument("--run-id", default=None, help="Run ID to evaluate (required unless --aggregate-all).")
    parser.add_argument("--base-model-id", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--checkpoint-dir", default=None, help="Omit for A0 Base Zero-Shot evaluation.")
    parser.add_argument("--locked-manifest", default="artifacts/manifests/biomed_locked_test_v1.json")
    parser.add_argument("--max-cases", type=int, default=None, help="Optional cap for quick smoke eval.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--final-report", action="store_true", help="Use 10,000 bootstrap resamples (default 1,000).")
    parser.add_argument("--aggregate-all", action="store_true", help="Aggregate all runs into ablation_a0_a6_summary.json with Holm-Bonferroni.")
    parser.add_argument("--baseline-run-id", default="a0_base_qwen35_9b")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    if args.aggregate_all and not args.run_id:
        summary = aggregate_ablation_a0_a6_summary(
            baseline_run_id=args.baseline_run_id,
            final_report=args.final_report,
            seed=args.seed,
        )
        print(json.dumps(summary, indent=2))
        print("\n[ABLATION A0-A6 SUMMARY READY] Saved to artifacts/reports/ablation_a0_a6_summary.json")
        return 0

    if not args.run_id:
        parser.error("--run-id is required unless --aggregate-all is specified.")

    # Official single-pass access to Locked Test (explicitly authorized ONLY in NB06!)
    cases = load_evaluation_split(args.locked_manifest, is_interactive_ui=False, allow_locked_test=True)
    if args.max_cases and args.max_cases < len(cases):
        # Balanced sampling across Track A, Track B answerable, and Track B abstention traps
        t_a = [c for c in cases if c.get("eval_track") == "track_a_parametric_clinical_qa"]
        t_b_ans = [c for c in cases if c.get("eval_track") == "track_b_grounded_biomedical_rag" and not c.get("is_abstention_trap")]
        t_b_trap = [c for c in cases if c.get("eval_track") == "track_b_grounded_biomedical_rag" and c.get("is_abstention_trap")]
        n_a = max(1, args.max_cases // 2)
        n_trap = max(1, args.max_cases // 5) if t_b_trap else 0
        n_b = max(0, args.max_cases - n_a - n_trap)
        cases = t_a[:n_a] + t_b_ans[:n_b] + t_b_trap[:n_trap]

    preds = _generate_predictions_hf(
        base_model_id=args.base_model_id,
        checkpoint_dir=args.checkpoint_dir,
        cases=cases,
        batch_size=args.batch_size,
    )
    out_dir = Path("artifacts/reports/locked_test_eval") / args.run_id
    report = evaluate_dual_track_predictions(
        cases,
        preds,
        final_report=args.final_report,
        output_dir=out_dir,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))
    print(f"\n[LOCKED TEST EVAL COMPLETE] Saved to {out_dir / 'eval_locked_test.json'}")
    if args.aggregate_all:
        aggregate_ablation_a0_a6_summary(
            baseline_run_id=args.baseline_run_id,
            final_report=args.final_report,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
