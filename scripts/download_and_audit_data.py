"""CLI backing NB01: Download 5 Biomedical Datasets, Run 8-Point Quality Audit & Freeze Anti-Leakage Splits."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_biomed_nlp.data.anti_leakage import build_unified_anti_leakage_splits
from clinical_biomed_nlp.data.download import download_all_biomedical_datasets
from clinical_biomed_nlp.data.quality_audit import audit_and_clean_datasets
from clinical_biomed_nlp.utils.config import load_yaml
from clinical_biomed_nlp.utils.reproducibility import read_jsonl, set_global_seed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="NB01 CLI: Download biomedical datasets, run 8-point quality audit, and lock anti-leakage splits."
    )
    parser.add_argument("--base-config", default="configs/base.yaml")
    parser.add_argument("--datasets-root", default="datasets")
    parser.add_argument("--manifests-dir", default="artifacts/manifests")
    parser.add_argument("--audit-out", default="artifacts/reports/data_quality_audit.json")
    parser.add_argument("--mode", choices=["pilot_and_core", "full_scale"], default="pilot_and_core")
    parser.add_argument("--skip-download", action="store_true", help="Reuse already downloaded JSONL files in datasets/.")
    parser.add_argument("--max-rows-per-source", type=int, default=None, help="Optional cap for rapid smoke downloads.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    cfg = load_yaml(args.base_config)
    ds_root = Path(args.datasets_root)
    stage_timings: dict[str, float] = {}

    if not args.skip_download:
        print("=== [NB01 STEP 1/3] Downloading 5 Open-License Biomedical Datasets ===")
        t0 = time.perf_counter()
        dl_summary = download_all_biomedical_datasets(
            datasets_root=ds_root,
            include_trec_covid_corpus=True,
            max_rows_per_source=args.max_rows_per_source,
        )
        stage_timings["download_s"] = round(time.perf_counter() - t0, 2)
        print(json.dumps(dl_summary, indent=2))
    else:
        print("=== [NB01 STEP 1/3] Skipping download (loading local JSONL cache) ===")
        stage_timings["download_s"] = 0.0

    print("\n=== [NB01 STEP 2/3] Running 8-Point Dataset Quality Audit ===")
    t1 = time.perf_counter()
    raw_datasets = {
        "medmcqa": read_jsonl(ds_root / "medmcqa_normalized.jsonl"),
        "pubmedqa_pqa_artificial": read_jsonl(ds_root / "pubmedqa_pqa_artificial.jsonl"),
        "pubmedqa_pqa_labeled": read_jsonl(ds_root / "pubmedqa_pqa_labeled.jsonl"),
        "pubmedqa_pqa_unlabeled": read_jsonl(ds_root / "pubmedqa_pqa_unlabeled.jsonl"),
        "ragbench_biomed": read_jsonl(ds_root / "ragbench_biomed.jsonl"),
        "medqa_usmle": read_jsonl(ds_root / "medqa_usmle.jsonl"),
    }
    trec_corpus = (
        read_jsonl(ds_root / "trec_covid_corpus.jsonl")
        if (ds_root / "trec_covid_corpus.jsonl").exists()
        else []
    )
    cleaned, audit_report = audit_and_clean_datasets(
        raw_datasets,
        output_json=args.audit_out,
    )
    stage_timings["quality_audit_s"] = round(time.perf_counter() - t1, 2)
    print(audit_report.model_dump_json(indent=2))
    if not audit_report.audit_passed:
        print("ERROR: 8-Point Dataset Quality Audit FAILED!", file=sys.stderr)
        return 1

    print("\n=== [NB01 STEP 3/3] Applying Global Specialty Exclusion & 3-Tier Anti-Leakage Splits ===")
    manifest = build_unified_anti_leakage_splits(
        cleaned,
        trec_covid_corpus=trec_corpus,
        base_cfg=cfg,
        manifests_dir=args.manifests_dir,
        mode=args.mode,
        seed=args.seed,
    )
    manifest.stage_timings_s.update(stage_timings)
    (Path(args.manifests_dir) / "biomed_split_v1.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    print(manifest.model_dump_json(indent=2))
    print("\n[NB01 COMPLETE] All anti-leakage invariants PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
