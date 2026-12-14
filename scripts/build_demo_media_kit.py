"""CLI backing NB07: Build 5 1080p Charts, Beginner GPU Showcase HTML, 1-Click ZIP & Run 10-Category Rubric."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_biomed_nlp.data.anti_leakage import load_evaluation_split
from clinical_biomed_nlp.showcase.live_chat_engine import LiveClinicalChatEngine
from clinical_biomed_nlp.showcase.media_kit import build_nlp_demo_media_kit
from clinical_biomed_nlp.utils.reproducibility import read_jsonl


def _load_json_if_exists(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _format_live_reply_for_card(rep: dict[str, Any] | None) -> tuple[str, str]:
    if not rep:
        return "—", "N/A"
    parsed = rep.get("parsed_output") or {}
    abstain = bool(rep.get("abstain_active"))
    t1 = rep.get("tier1_citation") or {}
    t2 = rep.get("tier2_faithfulness") or {}

    if abstain:
        badge = f"ABSTAIN SHIELD · {rep.get('latency_ms')} ms"
    elif t1.get("exact_all_valid") is True:
        badge = f"Tier-1 Exact Quote PASS · {rep.get('latency_ms')} ms"
    elif rep.get("json_schema_valid"):
        badge = f"JSON OK · {rep.get('latency_ms')} ms"
    else:
        badge = f"JSON/Cite UNVERIFIED · {rep.get('latency_ms')} ms"

    lines = [
        f"Verdict: {parsed.get('verdict') or parsed.get('answer_choice') or 'RAW_OUTPUT'}",
        f"Rationale: {parsed.get('clinical_rationale') or rep.get('raw_text', '')[:450]}",
    ]
    cites = parsed.get("citations") or []
    if cites:
        lines.append("Citations:")
        for c in cites[:3]:
            lines.append(f"  - [{c.get('doc_id')}] \"{c.get('verbatim_quote')}\"")
    if t2.get("faithful") is not None:
        lines.append(f"Tier-2 Claim Faithfulness: {'PASS' if t2.get('faithful') else 'UNVERIFIED'}")
    return "\n".join(lines), badge


def _generate_live_showcase_comparisons(
    art: Path,
    repo_root: Path,
    *,
    num_normal: int = 2,
    num_traps: int = 2,
) -> list[dict[str, Any]]:
    show_manifest = art / "manifests/biomed_showcase_pool_v1.json"
    if not show_manifest.exists():
        return []
    show_cases = load_evaluation_split(show_manifest, is_interactive_ui=True)
    selected = [
        *[c for c in show_cases if not c.get("is_abstention_trap")][:num_normal],
        *[c for c in show_cases if c.get("is_abstention_trap")][:num_traps],
    ]
    if not selected:
        return []

    engine = LiveClinicalChatEngine(repo_root=repo_root, artifacts_root=art)
    if engine.active_checkpoint == "base_zero_shot":
        return []

    comparisons: list[dict[str, Any]] = []
    for sc in selected:
        turn = engine.chat_turn(
            str(sc.get("question") or ""),
            mode="side_by_side",
            preset_docs=list(sc.get("context_docs") or []),
            max_new_tokens=512,
        )
        left_txt, left_badge = _format_live_reply_for_card(turn.get("baseline_reply"))
        right_txt, right_badge = _format_live_reply_for_card(turn.get("primary_reply"))
        comparisons.append(
            {
                "case_id": sc.get("case_id"),
                "scenario_label": sc.get("slice_tag", "SHOWCASE_POOL"),
                "question": sc.get("question"),
                "left_model": "A0: Base Qwen3.5-9B (Zero-Shot)",
                "left_badge": left_badge,
                "left_output": left_txt,
                "right_model": f"Aligned ({engine.active_checkpoint})",
                "right_badge": right_badge,
                "right_output": right_txt,
            }
        )
    out_cmp = art / "reports/showcase_pool_comparisons.json"
    out_cmp.parent.mkdir(parents=True, exist_ok=True)
    out_cmp.write_text(json.dumps(comparisons, indent=2, ensure_ascii=False), encoding="utf-8")
    return comparisons


def main() -> int:
    parser = argparse.ArgumentParser(description="NB07 CLI: Build offline Beginner GPU Showcase & Media Kit ZIP.")
    parser.add_argument("--artifacts-root", default="artifacts")
    parser.add_argument("--executed-nb07", default="notebooks/NB07_showcase_and_media_kit.ipynb")
    parser.add_argument(
        "--generate-live-showcase",
        action="store_true",
        help="Run live GPU side-by-side inference on Showcase Pool (Base A0 vs best checkpoint) before rendering HTML.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    art = Path(args.artifacts_root)
    hw_profile = _load_json_if_exists(art / "env/weblab_hardware_profile.json") or {}
    bench_gpu = _load_json_if_exists(art / "reports/benchmark_a100_80gb.json") or {}
    bench_cpu = _load_json_if_exists(art / "reports/benchmark_cpu_only.json")

    # Collect pilot VRAM rows from NB00 preflight report + actual trained checkpoints
    pilot_rows: list[dict[str, Any]] = []
    pf = _load_json_if_exists(art / "env/model_preflight_report.json") or {}
    for rep in pf.values():
        pilot_rows.extend(rep.get("pilot_results", []))

    checkpoints: list[dict[str, Any]] = []
    if (art / "checkpoints").exists():
        for mf in sorted((art / "checkpoints").glob("*/checkpoint_meta.json")):
            ck = json.loads(mf.read_text(encoding="utf-8"))
            checkpoints.append(ck)
            pilot_rows.append(
                {
                    "workload_tag": f"Trained: {ck.get('run_id', mf.parent.name)}",
                    "peak_vram_allocated_gib": float(ck.get("peak_vram_allocated_gib", 0.0)),
                    "peak_vram_reserved_gib": float(ck.get("peak_vram_reserved_gib", 0.0)),
                }
            )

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
    if args.generate_live_showcase:
        showcase_comparisons = _generate_live_showcase_comparisons(art, repo_root)
    if not showcase_comparisons:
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
                            "left_output": "Run build_demo_media_kit.py --generate-live-showcase to populate live checkpoint comparison.",
                            "right_model": "A5: Qwen3.5 SFT + DPO + ABSTAIN",
                            "right_output": f"Gold reference verdict: {sc.get('gold_verdict')} | Answer: {sc.get('gold_answer_choice')}",
                        }
                    )

    beginner_context = {
        "hardware_profile": hw_profile,
        "preflight_report": pf,
        "checkpoints": checkpoints,
        "bench_gpu": bench_gpu,
        "bench_cpu": bench_cpu,
        "eval_reports": eval_reports,
    }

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
        beginner_context=beginner_context,
    )
    print(json.dumps(summary, indent=2))
    print(f"\n[MEDIA KIT READY] {summary['zip_path']} ({summary['zip_size_mb']} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
