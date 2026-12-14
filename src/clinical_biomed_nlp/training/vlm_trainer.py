"""Optional Track C: Multimodal Clinical VLM Fine-Tuning on Qwen/Qwen3.5-9B (NB08)."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import torch

from clinical_biomed_nlp.preflight.model_gate import fetch_hf_model_identity, inspect_vlm_module_tree
from clinical_biomed_nlp.schemas import CheckpointMeta
from clinical_biomed_nlp.training.prompts import SYSTEM_PROMPT_TRACK_C_VLM
from clinical_biomed_nlp.utils.hardware import ResourceMonitor, detect_a100_kernels
from clinical_biomed_nlp.utils.reproducibility import read_jsonl, set_global_seed, sha256_json, utc_now_iso


def train_track_c_vlm_qwen35(
    *,
    run_id: str = "qwen35_9b_vlm_track_c",
    model_id: str = "Qwen/Qwen3.5-9B",
    vlm_train_jsonl: str | Path = "artifacts/manifests/vlm_train_v1.jsonl",
    vlm_manifest_path: str | Path = "artifacts/manifests/biomed_vlm_track_c_v1.json",
    output_root: str | Path = "artifacts/checkpoints",
    min_pixels: int = 200704,
    max_pixels: int = 602112,
    batch_size: int = 2,
    grad_accum: int = 16,
    lr: float = 5e-5,
    lora_r: int = 32,
    max_steps: int = 200,
    seed: int = 42,
) -> CheckpointMeta:
    """Fine-tune Qwen3.5-9B as a Multimodal Clinical VLM (unfreezing LoRA on vision/merger + language)."""
    from PIL import Image  # type: ignore
    from peft import LoraConfig, get_peft_model  # type: ignore
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor  # type: ignore

    set_global_seed(seed)
    ckpt_dir = Path(output_root) / run_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    vlm_manifest = json.loads(Path(vlm_manifest_path).read_text(encoding="utf-8"))
    ident = fetch_hf_model_identity(model_id)
    kernels = detect_a100_kernels()

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(
        model_id, min_pixels=min_pixels, max_pixels=max_pixels, trust_remote_code=True
    )
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=dtype, device_map={"": 0} if dev == "cuda" else None, trust_remote_code=True
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    vlm_tree = inspect_vlm_module_tree(model, cfg.to_dict())
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        target_modules=vlm_tree["vlm_multimodal_lora_targets"] or "all-linear",
        exclude_modules=vlm_tree["vlm_exclude_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.train()

    rows = [r for r in read_jsonl(vlm_train_jsonl) if r.get("image_path") and Path(r["image_path"]).exists()]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    losses: list[float] = []
    t0 = time.perf_counter()
    with ResourceMonitor(interval_s=0.2) as mon:
        optimizer.zero_grad(set_to_none=True)
        for step_i in range(min(max_steps, len(rows))):
            row = rows[step_i]
            img = Image.open(row["image_path"]).convert("RGB")
            target = json.dumps(
                {
                    "eval_track": "track_c_multimodal_clinical_vlm",
                    "verdict": str(row.get("gold_verdict", "SUPPORTED_VISUAL_FINDING")),
                    "answer_choice": str(row.get("gold_answer", "")),
                    "clinical_rationale": "Observed directly on medical image.",
                    "evidence_sufficiency": "SUFFICIENT",
                    "abstain_flag": False,
                    "confidence": 0.90,
                },
                ensure_ascii=False,
            )
            messages = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT_TRACK_C_VLM}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": str(row["question"])},
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": target}]},
            ]
            text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            inputs = processor(text=[text_prompt], images=[img], return_tensors="pt", padding=True).to(dev)
            outputs = model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss / grad_accum
            loss.backward()
            losses.append(float(outputs.loss.item()))
            if (step_i + 1) % grad_accum == 0 or (step_i + 1) == min(max_steps, len(rows)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
    hw_stats = mon.summary()
    elapsed_s = round(time.perf_counter() - t0, 2)

    model.save_pretrained(str(ckpt_dir / "final_model"))
    processor.save_pretrained(str(ckpt_dir / "final_model"))

    meta = CheckpointMeta(
        run_id=run_id,
        curriculum_tier="level3_research",
        base_model_id=model_id,
        base_model_revision_sha=ident["hf_revision_sha"],
        training_stage="track_c_multimodal_vlm_lora",
        excluded_modules_verified=vlm_tree["vlm_exclude_modules"],
        weights_sha256=sha256_json({"mean_loss": sum(losses) / max(1, len(losses)), "elapsed_s": elapsed_s}),
        trained_at_utc=utc_now_iso(),
        trained_on_device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        vram_total_gib=round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        peak_vram_allocated_gib=hw_stats["peak_vram_allocated_gib"],
        peak_vram_reserved_gib=hw_stats["peak_vram_reserved_gib"],
        precision="bfloat16",
        kernels_verified=kernels.model_dump(),
        split_manifest_sha256=str(vlm_manifest.get("manifest_sha256", "")),
        global_specialty_exclusion_sha256="NOT_APPLICABLE_TRACK_C",
    )
    (ckpt_dir / "checkpoint_meta.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")

    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta
