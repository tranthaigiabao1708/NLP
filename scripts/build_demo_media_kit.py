"""CLI backing NB07: Build 5 1080p Charts, Showcase Pool HTML, 1-Click ZIP & Run 10-Category Rubric."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_biomed_nlp.data.anti_leakage import load_evaluation_split
from clinical_biomed_nlp.showcase.media_kit import build_nlp_demo_media_kit
from clinical_biomed_nlp.utils.reproducibility import read_jsonl


def _load_json_if_exists(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> int:
    parser = argparse.ArgumentParser(description="NB07 CLI: Build offline Media Kit ZIP & verify 10-point rubric.")
    parser.add_argument("--artifacts-root", default="artifacts")
    parser.add_argument("--executed-nb07", default="notebooks/NB07_showcase_and_media_kit.ipynb")
    args = parser.parse_args()

    art = Path(args.artifacts_root)
    bench_gpu = _load_json_if_exists(art / "reports/benchmark_a100_80gb.json") or {}
    bench_cpu = _load_json_if_exists(art / "reports/benchmark_cpu_only.json")

    # Collect pilot VRAM rows from NB00 preflight report
    pilot_rows: list[dict[str, Any]] = []
    pf = _load_json_if_exists(art / "env/model_preflight_report.json") or {}
    for rep in pf.values():
        pilot_rows.extend(rep.get("pilot_results", []))

    # Collect measured training curves from artifacts/runs/*/metrics.jsonl
    curves: dict[str, list[dict[str, float]]] = {}
    if (art / "runs").exists():
        for mf in sorted((art / "runs").glob("*/metrics.jsonl")):
            rows = [r for r in read_jsonl(mf) if ("eval_loss" in r or "loss" in r)]
            if rows:
                curves[mf.parent.name] = [
                    {
                        "step": float(r.get("step", i)),
                        "val_loss": float(r.get("eval_loss", r.get("loss", 0.0))),
                    }
                    for i, r in enumerate(rows)
                ]

    # Collect Locked Test eval reports + official Ablation A0-A6 summary if available
    eval_reports: dict[str, dict[str, Any]] = {}
    ablation_rows: list[dict[str, Any]] = []
    ablation_summary = _load_json_if_exists(art / "reports/ablation_a0_a6_summary.json")
    if ablation_summary and ablation_summary.get("ablation_table"):
        ablation_rows = list(ablation_summary["ablation_table"])
    if (art / "reports/locked_test_eval").exists():
        for ef in sorted((art / "reports/locked_test_eval").glob("*/eval_locked_test.json")):
            rid = ef.parent.name
            d = json.loads(ef.read_text(encoding="utf-8"))
            eval_reports[rid] = d
            if not ablation_summary:
                acc_obj = d.get("track_b_grounded_biomedical_rag", {}).get("tier3_clinical_correctness", {})
                if acc_obj.get("mean") is not None:
                    ci = acc_obj.get("ci_95") or [acc_obj["mean"], acc_obj["mean"]]
                    ablation_rows.append(
                        {
                            "id": rid[:8],
                            "name": rid,
                            "score_mean": acc_obj["mean"],
                            "ci_low": ci[0],
                            "ci_high": ci[1],
                        }
                    )

    # Strictly read Showcase Pool (NEVER Locked Test!)
    showcase_comparisons: list[dict[str, Any]] = []
    saved_showcase_preds = _load_json_if_exists(art / "reports/showcase_pool_comparisons.json")
    if isinstance(saved_showcase_preds, list) and saved_showcase_preds:
        showcase_comparisons = saved_showcase_preds
    else:
        show_manifest = art / "manifests/biomed_showcase_pool_v1.json"
        if show_manifest.exists():
            show_cases = load_evaluation_split(show_manifest, is_interactive_ui=True)[:6]
            for sc in show_cases:
                showcase_comparisons.append(
                    {
                        "case_id": sc.get("case_id"),
                        "scenario_label": sc.get("slice_tag", "SHOWCASE_POOL"),
                        "question": sc.get("question"),
                        "left_model": "A0: Base Qwen3.5-9B (Zero-Shot)",
                        "left_output": "Run live Showcase inference in NB07 to populate side-by-side comparison from checkpoint.",
                        "right_model": "A5: Qwen3.5 SFT + DPO + ABSTAIN",
                        "right_output": f"Gold reference verdict: {sc.get('gold_verdict')} | Answer: {sc.get('gold_answer_choice')}",
                    }
                )

    summary = build_nlp_demo_media_kit(
        artifacts_root=art,
        bench_gpu=bench_gpu,
        bench_cpu=bench_cpu,
        pilot_rows=pilot_rows,
        training_curves=curves,
        ablation_rows=ablation_rows,
        eval_reports=eval_reports,
        showcase_comparisons=showcase_comparisons,
        executed_nb07_path=args.executed_nb07,
    )
    print(json.dumps(summary, indent=2))
    print(f"\n[MEDIA KIT READY] {summary['zip_path']} ({summary['zip_size_mb']} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
