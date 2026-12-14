"""CLI backing NB04: Fair CPU vs A100 PCIe 80 GB Benchmarks (Kernel Ablation, Pilot OOM Wall & vLLM HBM2e)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_biomed_nlp.benchmark.runner import (
    benchmark_training_kernel_ablation,
    benchmark_vllm_hbm2e_throughput,
    save_benchmark_report,
)
from clinical_biomed_nlp.utils.reproducibility import set_global_seed


def main() -> int:
    parser = argparse.ArgumentParser(description="NB04 CLI: Fair CPU vs A100 80GB benchmark suite.")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--run-vllm", action="store_true")
    parser.add_argument("--vllm-models", nargs="+", default=["Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-27B"])
    parser.add_argument("--output", default="artifacts/reports/benchmark_a100_80gb.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    payload: dict = {"device_requested": args.device, "kernel_ablation": [], "vllm_hbm2e": []}
    payload["kernel_ablation"] = benchmark_training_kernel_ablation(
        model_id=args.model_id,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        warmup=args.warmup,
        steps=args.steps,
        device=args.device,
    )
    if args.run_vllm and args.device == "cuda":
        for vm in args.vllm_models:
            try:
                payload["vllm_hbm2e"].extend(
                    benchmark_vllm_hbm2e_throughput(model_id=vm, prompt_len=4096, max_new_tokens=256, batch_sizes=[1, 8, 32, 64])
                )
            except Exception as exc:
                payload["vllm_hbm2e"].append({"model_id": vm, "status": f"SKIPPED_OR_ERROR: {exc}"})

    out = save_benchmark_report(payload, args.output)
    print(json.dumps(payload, indent=2))
    print(f"\n[BENCHMARK SAVED] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
