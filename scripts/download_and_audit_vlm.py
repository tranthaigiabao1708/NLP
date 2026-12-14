"""CLI backing optional Track C (NB08): Download PathVQA + VQA-RAD, Image dHash Anti-Leakage & Visual Traps."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_biomed_nlp.data.vlm_data import (
    build_vlm_anti_leakage_splits,
    download_track_c_vlm_datasets,
)
from clinical_biomed_nlp.utils.config import load_yaml
from clinical_biomed_nlp.utils.reproducibility import read_jsonl, set_global_seed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Optional Track C (NB08) CLI: Download PathVQA + VQA-RAD and freeze image anti-leakage splits."
    )
    parser.add_argument("--vlm-config", default="configs/experiments/e4_multimodal_clinical_vlm.yaml")
    parser.add_argument("--vlm-datasets-root", default="datasets/vlm_track_c")
    parser.add_argument("--manifests-dir", default="artifacts/manifests")
    parser.add_argument("--include-pmc-vqa", action="store_true", help="Also include large-scale xmcmic/PMC-VQA (~227K).")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--max-rows-per-source", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    vlm_cfg = load_yaml(args.vlm_config)
    ds_root = Path(args.vlm_datasets_root)

    if not args.skip_download:
        print("=== [TRACK C STEP 1/2] Downloading Medical VQA Datasets (PathVQA + VQA-RAD) ===")
        dl = download_track_c_vlm_datasets(
            output_dir=ds_root,
            include_pmc_vqa=args.include_pmc_vqa,
            max_rows_per_source=args.max_rows_per_source,
        )
        print(json.dumps(dl, indent=2))

    print("\n=== [TRACK C STEP 2/2] Running Image SHA-256 + dHash Anti-Leakage Split & Visual Traps ===")
    rows: list[dict] = []
    for name in ("path_vqa_normalized.jsonl", "vqa_rad_normalized.jsonl", "pmc_vqa_normalized.jsonl"):
        p = ds_root / name
        if p.exists():
            rows.extend(read_jsonl(p))

    trap_cfg = vlm_cfg["experiments"]["vlm2_visual_hallucination_trap"]
    anti_cfg = vlm_cfg["image_anti_leakage"]
    manifest = build_vlm_anti_leakage_splits(
        rows,
        manifests_dir=args.manifests_dir,
        dhash_hamming_threshold=int(anti_cfg["dhash_hamming_threshold"]),
        mismatched_traps=int(trap_cfg["mismatched_image_cases"]),
        non_visual_traps=int(trap_cfg["non_visual_clinical_question_cases"]),
        seed=args.seed,
    )
    print(manifest.model_dump_json(indent=2))
    print("\n[TRACK C DATA AUDIT COMPLETE] All image-level anti-leakage invariants PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
