"""CLI backing Optional Track C (NB08): Multimodal Clinical VLM Training on Qwen3.5-9B."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_biomed_nlp.training.vlm_trainer import train_track_c_vlm_qwen35


def main() -> int:
    parser = argparse.ArgumentParser(description="Optional Track C (NB08) CLI: Train Qwen3.5-9B Clinical VLM.")
    parser.add_argument("--run-id", default="qwen35_9b_vlm_track_c")
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--min-pixels", type=int, default=200704)
    parser.add_argument("--max-pixels", type=int, default=602112)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    meta = train_track_c_vlm_qwen35(
        run_id=args.run_id,
        model_id=args.model_id,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        max_steps=args.max_steps,
        lr=args.lr,
        lora_r=args.lora_r,
        seed=args.seed,
    )
    print(meta.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
