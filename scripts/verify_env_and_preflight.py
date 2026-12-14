"""CLI backing NB00: Hardware Verification + 6-Step Model Preflight Gate + Dynamic Pilot Admission."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_biomed_nlp.preflight.model_gate import run_live_hf_model_preflight
from clinical_biomed_nlp.utils.config import load_yaml
from clinical_biomed_nlp.utils.hardware import verify_hardware_environment
from clinical_biomed_nlp.utils.reproducibility import set_global_seed, write_env_freeze


def main() -> int:
    parser = argparse.ArgumentParser(
        description="NB00 CLI: Verify A100 hardware/kernels and run live 6-Step Model Preflight & Pilot Admission."
    )
    parser.add_argument("--work-dir", default=".")
    parser.add_argument("--hardware-out", default="artifacts/env/weblab_hardware_profile.json")
    parser.add_argument("--preflight-out", default="artifacts/env/model_preflight_report.json")
    parser.add_argument("--env-freeze-out", default="artifacts/env/env_freeze.txt")
    parser.add_argument("--hardware-only", action="store_true", help="Run only Hardware & Kernel Gate (Part A).")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["Qwen/Qwen3.5-9B"],
        help="Hugging Face model IDs to inspect and smoke-test in Model Preflight Gate.",
    )
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--run-pilot", action="store_true", help="Run progressive Pilot Admission probes.")
    parser.add_argument("--pilot-seq-lens", nargs="+", type=int, default=[2048, 4096])
    parser.add_argument("--pilot-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    hw = verify_hardware_environment(output_json=args.hardware_out, work_dir=args.work_dir)
    write_env_freeze(args.env_freeze_out)

    print("=== [NB00 PART A] HARDWARE & KERNEL GATE ===")
    print(hw.model_dump_json(indent=2))
    print(
        f"\n[HARDWARE GATE] GPU={hw.gpu_name} | VRAM={hw.vram_total_gib} GiB (Free={hw.vram_free_gib} GiB) "
        f"| Selected Profile={hw.selected_profile} | Status={hw.gate_status}"
    )

    if args.hardware_only:
        return 0

    # Resolve dynamic pilot margins from selected hardware profile YAML
    profile_path = Path("configs/hardware") / f"{hw.selected_profile}.yaml"
    min_free_gib = 72.0
    safety_margin_gib = 6.0
    if profile_path.exists():
        p_cfg = load_yaml(profile_path)
        gate_cfg = p_cfg.get("model_preflight_gate", {}).get("pilot_admission_gate", {})
        min_free_gib = float(gate_cfg.get("minimum_free_vram_gib", min_free_gib))
        safety_margin_gib = float(gate_cfg.get("safety_margin_gib", safety_margin_gib))

    print("\n=== [NB00 PART B] 6-STEP MODEL PREFLIGHT GATE ===")
    reports: dict[str, dict] = {}
    all_passed = True
    for model_id in args.models:
        print(f"\n--- Preflighting {model_id} ---")
        rep = run_live_hf_model_preflight(
            model_id=model_id,
            use_lora_for_smoke=True,
            lora_r=args.lora_r,
            run_pilot=args.run_pilot,
            pilot_seq_lens=args.pilot_seq_lens,
            pilot_steps=args.pilot_steps,
            minimum_free_vram_gib=min_free_gib,
            safety_margin_gib=safety_margin_gib,
        )
        reports[model_id] = rep.model_dump()
        print(rep.model_dump_json(indent=2))
        if rep.overall_gate_status != "PASS":
            all_passed = False

    out_path = Path(args.preflight_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"\n[MODEL PREFLIGHT SAVED] {out_path} | Overall={'PASS' if all_passed else 'FAIL'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
