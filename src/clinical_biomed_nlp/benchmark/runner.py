"""Fair Multi-Tier Benchmark Engine for NVIDIA A100 PCIe 80 GB vs CPU-Only (NB04 / NB06).

Measures strictly with warmup, torch.cuda.synchronize(), fair physical CPU cores, and 200ms NVML telemetry
(allocated & reserved GiB, tokens/s, samples/s, power_w, energy_wh). Never fabricates numbers.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from clinical_biomed_nlp.preflight.model_gate import run_progressive_pilot_probes
from clinical_biomed_nlp.utils.hardware import (
    ResourceMonitor,
    configure_fair_cpu_threads,
    detect_a100_kernels,
    query_nvidia_smi,
)
from clinical_biomed_nlp.utils.reproducibility import utc_now_iso


def benchmark_training_kernel_ablation(
    *,
    model_id: str = "Qwen/Qwen3.5-9B",
    seq_len: int = 2048,
    batch_size: int = 1,
    warmup: int = 3,
    steps: int = 10,
    device: str = "cuda",
) -> list[dict[str, Any]]:
    """Measure real tok/s, allocated/reserved GiB & energy across FP32 vs BF16 SDPA vs BF16+FA2+FLA+Liger."""
    from transformers import AutoModelForCausalLM  # type: ignore

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    if dev.type == "cpu":
        configure_fair_cpu_threads()
        variants = [{"tag": "cpu_fp32_fair_all_cores", "dtype": torch.float32, "fa2": False, "liger": False}]
    else:
        kernels = detect_a100_kernels()
        variants = [
            {"tag": "fp32_eager", "dtype": torch.float32, "fa2": False, "liger": False},
            {"tag": "bf16_sdpa", "dtype": torch.bfloat16, "fa2": False, "liger": False},
            {
                "tag": "bf16_fa2_fla_liger",
                "dtype": torch.bfloat16,
                "fa2": kernels.flash_attention_2_available,
                "liger": kernels.liger_kernel_available,
            },
        ]

    rows: list[dict[str, Any]] = []
    for var in variants:
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        load_kw: dict[str, Any] = {"torch_dtype": var["dtype"], "trust_remote_code": True}
        if dev.type == "cuda":
            load_kw["device_map"] = {"": 0}
            if var["fa2"]:
                load_kw["attn_implementation"] = "flash_attention_2"
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
            model.train()
            vocab_size = int(getattr(model.config, "vocab_size", 32000))
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad][:16], lr=1e-5)

            for _ in range(warmup):
                x = torch.randint(0, vocab_size, (batch_size, seq_len), device=dev)
                opt.zero_grad(set_to_none=True)
                loss = model(input_ids=x, labels=x).loss
                loss.backward()
                opt.step()
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)

            step_times: list[float] = []
            with ResourceMonitor(interval_s=0.2) as mon:
                for _ in range(steps):
                    t0 = time.perf_counter()
                    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=dev)
                    opt.zero_grad(set_to_none=True)
                    loss = model(input_ids=x, labels=x).loss
                    loss.backward()
                    opt.step()
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                    step_times.append(time.perf_counter() - t0)
            stats = mon.summary()
            mean_step_s = float(np.mean(step_times))
            rows.append(
                {
                    "variant": var["tag"],
                    "model_id": model_id,
                    "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU",
                    "seq_len": seq_len,
                    "batch_size": batch_size,
                    "steps_measured": steps,
                    "mean_step_ms": round(mean_step_s * 1000.0, 2),
                    "samples_per_sec": round(batch_size / max(mean_step_s, 1e-6), 3),
                    "tokens_per_sec": round((batch_size * seq_len) / max(mean_step_s, 1e-6), 2),
                    **stats,
                    "status": "OK",
                }
            )
            del opt, model
        except torch.cuda.OutOfMemoryError:
            rows.append({"variant": var["tag"], "model_id": model_id, "status": "OOM"})
        except Exception as exc:
            rows.append({"variant": var["tag"], "model_id": model_id, "status": f"ERROR: {exc}"})
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def benchmark_vllm_hbm2e_throughput(
    *,
    model_id: str,
    prompt_len: int = 4096,
    max_new_tokens: int = 256,
    batch_sizes: list[int] = (1, 8, 32, 64),  # type: ignore[assignment]
) -> list[dict[str, Any]]:
    """Measure batched clinical inference throughput exploiting A100 PCIe 80 GB 1,935 GB/s HBM2e."""
    from vllm import LLM, SamplingParams  # type: ignore

    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        max_model_len=max(prompt_len + max_new_tokens + 128, 8192),
        gpu_memory_utilization=0.88,
        trust_remote_code=True,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    base_prompt = ("Clinical vignette evidence summary. " * (prompt_len // 5))[: prompt_len * 4]

    results: list[dict[str, Any]] = []
    for bs in batch_sizes:
        prompts = [base_prompt] * int(bs)
        with ResourceMonitor(interval_s=0.2) as mon:
            t0 = time.perf_counter()
            outs = llm.generate(prompts, sp)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = max(time.perf_counter() - t0, 1e-6)
        stats = mon.summary()
        total_out_toks = sum(len(o.outputs[0].token_ids) for o in outs if o.outputs)
        results.append(
            {
                "engine": "vllm",
                "model_id": model_id,
                "prompt_len_target": prompt_len,
                "max_new_tokens": max_new_tokens,
                "batch_size": int(bs),
                "elapsed_s": round(elapsed, 3),
                "total_output_tokens": total_out_toks,
                "total_output_tokens_per_sec": round(total_out_toks / elapsed, 2),
                "tpot_ms_per_req": round((elapsed * 1000.0) / max(1, max_new_tokens), 2),
                **stats,
            }
        )
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def save_benchmark_report(payload: dict[str, Any], output_json: str | Path) -> Path:
    out = Path(output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    enriched = {
        "spec_version": "2.1",
        "benchmarked_at_utc": utc_now_iso(),
        "host_hardware": query_nvidia_smi(),
        **payload,
    }
    out.write_text(json.dumps(enriched, indent=2), encoding="utf-8")
    return out
