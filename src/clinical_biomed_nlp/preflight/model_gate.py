"""6-Step Live Model Preflight Gate & Progressive Pilot Admission Runner (NB00 / NB04).

Never assumes Qwen3.5 module names, vision tower names, kernel dispatch, or VRAM ceilings from YAML alone.
Inspects the live model config + named_modules() tree, verifies BF16 & forward/backward smoke tests,
and runs progressive sequence-length pilot admission probes (2K -> 4K -> 8K -> 16K).
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn

from clinical_biomed_nlp.schemas import ModelPreflightReport, PilotAdmissionResult
from clinical_biomed_nlp.utils.hardware import (
    ResourceMonitor,
    detect_a100_kernels,
    evaluate_pilot_admission,
    get_runtime_free_vram_gib,
)
from clinical_biomed_nlp.utils.reproducibility import utc_now_iso

VISION_PREFIX_HINTS = ("visual", "vision_tower", "vision_model", "merger", "multi_modal_projector")
HYBRID_LINEAR_HINTS = ("linear_attn", "deltanet", "gated_delta", "mamba", "ssm", "conv1d")
FULL_ATTN_HINTS = ("self_attn", "q_proj", "k_proj", "v_proj", "o_proj")
EXCLUDE_HEAD_HINTS = ("lm_head", "embed_tokens", "wte")


def inspect_module_tree(model: nn.Module) -> dict[str, Any]:
    """Inspect a live PyTorch model's module hierarchy to extract exact exclusion & LoRA targets."""
    vision_roots: set[str] = set()
    lora_leaf_names: set[str] = set()
    has_hybrid_linear = False
    has_full_attn = False
    total_params = sum(p.numel() for p in model.parameters())

    for full_name, mod in model.named_modules():
        if not full_name:
            continue
        low = full_name.lower()
        parts = full_name.split(".")
        leaf = parts[-1]

        # Detect top-level or nested vision/multimodal branches
        for hint in VISION_PREFIX_HINTS:
            if any(seg.lower() == hint or seg.lower().startswith(hint) for seg in parts):
                matched_seg = next(
                    seg for seg in parts if seg.lower() == hint or seg.lower().startswith(hint)
                )
                vision_roots.add(matched_seg)

        if any(h in low for h in HYBRID_LINEAR_HINTS):
            has_hybrid_linear = True
        if any(h in low for h in FULL_ATTN_HINTS):
            has_full_attn = True

        # Collect linear layer leaf names OUTSIDE vision branches and output lm_head
        if isinstance(mod, nn.Linear):
            in_vision = any(seg in vision_roots for seg in parts)
            if not in_vision and leaf not in EXCLUDE_HEAD_HINTS:
                lora_leaf_names.add(leaf)

    exclude_modules = sorted(vision_roots | {"lm_head"})
    return {
        "total_params_billions": round(total_params / 1e9, 3),
        "vision_modules_detected": sorted(vision_roots),
        "verified_exclude_modules": exclude_modules,
        "verified_lora_target_leaf_names": sorted(lora_leaf_names),
        "has_hybrid_linear_or_deltanet_layers": has_hybrid_linear,
        "has_full_attention_layers": has_full_attn,
    }


def inspect_vlm_module_tree(model: nn.Module, config_dict: dict[str, Any] | None = None) -> dict[str, Any]:
    """Optional Track C VLM Preflight helper: discovers trainable vision+merger+language LoRA targets."""
    base_tree = inspect_module_tree(model)
    vision_roots = set(base_tree["vision_modules_detected"])
    vision_linear_leaves: set[str] = set()
    for full_name, mod in model.named_modules():
        if not full_name or not isinstance(mod, nn.Linear):
            continue
        parts = full_name.split(".")
        leaf = parts[-1]
        if any(seg in vision_roots for seg in parts) and leaf not in EXCLUDE_HEAD_HINTS:
            vision_linear_leaves.add(leaf)

    cfg = config_dict or {}
    vis_cfg = cfg.get("vision_config") or {}
    multimodal_targets = sorted(set(base_tree["verified_lora_target_leaf_names"]) | vision_linear_leaves)
    return {
        **base_tree,
        "vlm_ready": len(vision_roots) > 0,
        "vision_config_summary": {
            "patch_size": vis_cfg.get("patch_size"),
            "hidden_size": vis_cfg.get("hidden_size"),
            "depth": vis_cfg.get("depth") or vis_cfg.get("num_hidden_layers"),
        },
        "vlm_vision_lora_leaf_names": sorted(vision_linear_leaves),
        "vlm_multimodal_lora_targets": multimodal_targets,
        "vlm_exclude_modules": ["lm_head"],  # Only exclude lm_head when VLM mode unfreezes visual/merger
    }


def check_parameters_finite(model: nn.Module) -> bool:
    """Verify no NaN or Inf exists in loaded model weights."""
    for p in model.parameters():
        if p.is_floating_point() and not torch.isfinite(p.detach()).all().item():
            return False
    return True


def _compute_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    )


def run_forward_backward_smoke_test(
    model: nn.Module,
    vocab_size: int,
    seq_len: int = 128,
    batch_size: int = 1,
    steps: int = 2,
    device: str | torch.device = "cpu",
    lr: float = 1e-4,
) -> dict[str, Any]:
    """Run real forward -> loss -> backward -> optimizer.step() smoke test and confirm weights update."""
    dev = torch.device(device)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        return {
            "passed": False,
            "losses": [],
            "grad_norm": None,
            "weights_updated": False,
            "peak_allocated_gib": 0.0,
            "peak_reserved_gib": 0.0,
            "error": "No trainable parameters found in model.",
        }

    # Snapshot first trainable tensor to prove real weight update occurs
    probe_param = trainable[0]
    before_snapshot = probe_param.detach().clone()
    optimizer = torch.optim.AdamW(trainable, lr=lr)

    losses: list[float] = []
    last_grad_norm: float | None = None
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    try:
        for _ in range(steps):
            input_ids = torch.randint(0, max(vocab_size, 8), (batch_size, seq_len), device=dev)
            attention_mask = torch.ones_like(input_ids, device=dev)
            optimizer.zero_grad(set_to_none=True)
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
            if hasattr(out, "loss") and out.loss is not None:
                loss = out.loss
            else:
                logits = out.logits if hasattr(out, "logits") else out
                loss = _compute_lm_loss(logits, input_ids)
            if not torch.isfinite(loss).item():
                return {
                    "passed": False,
                    "losses": losses,
                    "grad_norm": None,
                    "weights_updated": False,
                    "peak_allocated_gib": 0.0,
                    "peak_reserved_gib": 0.0,
                    "error": f"Non-finite loss detected: {loss.item()}",
                }
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            if not (grad_norm == grad_norm and grad_norm < float("inf")):
                return {
                    "passed": False,
                    "losses": losses,
                    "grad_norm": grad_norm,
                    "weights_updated": False,
                    "peak_allocated_gib": 0.0,
                    "peak_reserved_gib": 0.0,
                    "error": f"Non-finite grad_norm detected: {grad_norm}",
                }
            optimizer.step()
            losses.append(round(float(loss.item()), 5))
            last_grad_norm = round(grad_norm, 5)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
    except Exception as exc:
        return {
            "passed": False,
            "losses": losses,
            "grad_norm": last_grad_norm,
            "weights_updated": False,
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)
            if dev.type == "cuda"
            else 0.0,
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved(dev) / (1024**3), 3)
            if dev.type == "cuda"
            else 0.0,
            "error": str(exc),
        }

    weights_updated = not torch.equal(before_snapshot, probe_param.detach())
    peak_alloc = (
        round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3) if dev.type == "cuda" else 0.0
    )
    peak_res = (
        round(torch.cuda.max_memory_reserved(dev) / (1024**3), 3) if dev.type == "cuda" else 0.0
    )
    return {
        "passed": bool(losses and weights_updated and last_grad_norm is not None and last_grad_norm > 0.0),
        "losses": losses,
        "grad_norm": last_grad_norm,
        "weights_updated": weights_updated,
        "peak_allocated_gib": peak_alloc,
        "peak_reserved_gib": peak_res,
        "error": None if weights_updated else "Trainable parameters did not change after optimizer.step()",
    }


def run_progressive_pilot_probes(
    *,
    workload_tag: str,
    model_id: str,
    model: nn.Module,
    vocab_size: int,
    seq_lens: list[int],
    batch_size: int = 1,
    pilot_steps: int = 20,
    minimum_free_vram_gib: float = 72.0,
    safety_margin_gib: float = 6.0,
    device: str | torch.device = "cuda",
    runtime_free_vram_override_gib: float | None = None,
) -> list[PilotAdmissionResult]:
    """Run progressive Pilot Admission probes (e.g. 2K -> 4K -> 8K -> 16K) without crashing on OOM."""
    dev = torch.device(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    results: list[PilotAdmissionResult] = []

    for seq_len in seq_lens:
        if dev.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)

        free_vram_gib = (
            runtime_free_vram_override_gib
            if runtime_free_vram_override_gib is not None
            else (get_runtime_free_vram_gib(dev.index or 0) if dev.type == "cuda" else 0.0)
        )

        optimizer = torch.optim.AdamW(trainable, lr=1e-5)
        model.train()
        steps_done = 0
        no_oom = True
        opt_ok = True
        t0 = time.perf_counter()

        with ResourceMonitor(interval_s=0.2, gpu_index=dev.index or 0) as mon:
            try:
                for _ in range(pilot_steps):
                    input_ids = torch.randint(0, max(vocab_size, 8), (batch_size, seq_len), device=dev)
                    attention_mask = torch.ones_like(input_ids, device=dev)
                    optimizer.zero_grad(set_to_none=True)
                    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
                    loss = (
                        out.loss
                        if (hasattr(out, "loss") and out.loss is not None)
                        else _compute_lm_loss(out.logits if hasattr(out, "logits") else out, input_ids)
                    )
                    if not torch.isfinite(loss).item():
                        opt_ok = False
                        break
                    loss.backward()
                    gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                    if not (gn == gn and gn < float("inf")):
                        opt_ok = False
                        break
                    optimizer.step()
                    steps_done += 1
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
            except torch.cuda.OutOfMemoryError:
                no_oom = False
                opt_ok = False
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception:
                opt_ok = False

        elapsed = max(time.perf_counter() - t0, 1e-6)
        stats = mon.summary()
        sec_per_step = elapsed / max(steps_done, 1)
        toks_per_sec = (steps_done * batch_size * seq_len) / elapsed if steps_done > 0 else 0.0

        pilot = evaluate_pilot_admission(
            workload_tag=f"{workload_tag}_seq{seq_len}",
            model_id=model_id,
            seq_len=seq_len,
            batch_size=batch_size,
            pilot_steps_requested=pilot_steps,
            pilot_steps_completed=steps_done,
            runtime_free_vram_gib=free_vram_gib,
            minimum_free_vram_gib=minimum_free_vram_gib,
            safety_margin_gib=safety_margin_gib,
            peak_vram_allocated_gib=stats["peak_vram_allocated_gib"],
            peak_vram_reserved_gib=stats["peak_vram_reserved_gib"],
            no_oom=no_oom,
            optimizer_step_succeeds=opt_ok,
            sec_per_step=sec_per_step,
            tokens_per_sec=toks_per_sec,
            avg_power_w=stats["avg_power_w"],
            energy_wh=stats["energy_wh"],
        )
        results.append(pilot)
        del optimizer
        if not no_oom:
            # Stop escalating seq_len once physical OOM is reached
            break
    return results


def fetch_hf_model_identity(model_id: str) -> dict[str, Any]:
    """Resolve exact Hugging Face commit SHA and license metadata via huggingface_hub."""
    try:
        from huggingface_hub import HfApi  # type: ignore

        info = HfApi().model_info(model_id)
        card_data = getattr(info, "card_data", None)
        license_val = getattr(card_data, "license", None) if card_data is not None else None
        if not license_val:
            for tag in getattr(info, "tags", []) or []:
                if isinstance(tag, str) and tag.startswith("license:"):
                    license_val = tag.split(":", 1)[1]
                    break
        return {
            "hf_revision_sha": str(getattr(info, "sha", "UNKNOWN")),
            "license": str(license_val) if license_val else "UNKNOWN",
        }
    except Exception as exc:
        return {"hf_revision_sha": f"UNRESOLVED ({exc})", "license": "UNKNOWN"}


def run_model_preflight_on_module(
    *,
    model_id: str,
    model: nn.Module,
    config_dict: dict[str, Any],
    hf_revision_sha: str,
    license_name: str | None = None,
    tokenizer_vocab_size: int | None = None,
    has_chat_template: bool = False,
    device: str | torch.device = "cpu",
    smoke_seq_len: int = 64,
    run_pilot: bool = False,
    pilot_seq_lens: list[int] | None = None,
    pilot_steps: int = 5,
    minimum_free_vram_gib: float = 0.0,
    safety_margin_gib: float = 0.0,
    runtime_free_vram_override_gib: float | None = None,
) -> ModelPreflightReport:
    """Execute the 6-Step Model Preflight Gate on an already-instantiated module (testable offline)."""
    tree = inspect_module_tree(model)
    finite_ok = check_parameters_finite(model)
    kernels = detect_a100_kernels()
    vocab_size = int(config_dict.get("vocab_size") or tokenizer_vocab_size or 32000)

    # Freeze detected vision branches before smoke test (matching Spec v2.1 D3)
    for name, param in model.named_parameters():
        if any(seg in tree["vision_modules_detected"] for seg in name.split(".")):
            param.requires_grad = False

    smoke = run_forward_backward_smoke_test(
        model=model,
        vocab_size=vocab_size,
        seq_len=smoke_seq_len,
        batch_size=1,
        steps=2,
        device=device,
    )

    pilots: list[PilotAdmissionResult] = []
    if run_pilot and smoke["passed"]:
        pilots = run_progressive_pilot_probes(
            workload_tag=model_id.replace("/", "_"),
            model_id=model_id,
            model=model,
            vocab_size=vocab_size,
            seq_lens=pilot_seq_lens or [2048, 4096],
            batch_size=1,
            pilot_steps=pilot_steps,
            minimum_free_vram_gib=minimum_free_vram_gib,
            safety_margin_gib=safety_margin_gib,
            device=device,
            runtime_free_vram_override_gib=runtime_free_vram_override_gib,
        )

    failures: list[str] = []
    if not hf_revision_sha or hf_revision_sha.startswith("UNRESOLVED"):
        failures.append(f"Unresolved HF revision SHA: {hf_revision_sha}")
    if not finite_ok:
        failures.append("Non-finite model parameters detected")
    if not smoke["passed"]:
        failures.append(f"Forward/backward smoke test failed: {smoke.get('error')}")

    return ModelPreflightReport(
        verified_at_utc=utc_now_iso(),
        model_id=model_id,
        hf_revision_sha=hf_revision_sha,
        license=license_name,
        tokenizer_vocab_size=tokenizer_vocab_size,
        has_chat_template=has_chat_template,
        architecture_class=model.__class__.__name__,
        model_type=str(config_dict.get("model_type", "unknown")),
        num_hidden_layers=config_dict.get("num_hidden_layers"),
        hidden_size=config_dict.get("hidden_size"),
        vocab_size=vocab_size,
        total_params_billions=tree["total_params_billions"],
        has_hybrid_linear_or_deltanet_layers=tree["has_hybrid_linear_or_deltanet_layers"],
        has_full_attention_layers=tree["has_full_attention_layers"],
        vision_modules_detected=tree["vision_modules_detected"],
        verified_exclude_modules=tree["verified_exclude_modules"],
        verified_lora_target_leaf_names=tree["verified_lora_target_leaf_names"],
        precision_validated=str(next(model.parameters()).dtype).replace("torch.", ""),
        precision_finite_ok=finite_ok,
        kernel_compatibility=kernels.model_dump(),
        smoke_test_passed=bool(smoke["passed"]),
        smoke_loss_values=smoke["losses"],
        smoke_grad_norm=smoke["grad_norm"],
        smoke_weights_updated=bool(smoke["weights_updated"]),
        smoke_peak_allocated_gib=float(smoke["peak_allocated_gib"]),
        smoke_peak_reserved_gib=float(smoke["peak_reserved_gib"]),
        pilot_results=pilots,
        overall_gate_status="PASS" if not failures else "FAIL",
        failure_reasons=failures,
    )


def run_live_hf_model_preflight(
    *,
    model_id: str,
    use_lora_for_smoke: bool = True,
    lora_r: int = 16,
    run_pilot: bool = False,
    pilot_seq_lens: list[int] | None = None,
    pilot_steps: int = 20,
    minimum_free_vram_gib: float = 72.0,
    safety_margin_gib: float = 6.0,
    output_json: str | Path | None = None,
) -> ModelPreflightReport:
    """Load a real Hugging Face model (e.g. Qwen/Qwen3.5-9B or 27B) on Web Lab GPU and run all 6 Preflight steps."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # type: ignore

    ident = fetch_hf_model_identity(model_id)
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    cfg_dict = cfg.to_dict() if hasattr(cfg, "to_dict") else {}
    # Extract nested text_config if multimodal early-fusion model (e.g. Qwen3.5)
    text_cfg = cfg_dict.get("text_config") or cfg_dict

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    # Measure usable free VRAM BEFORE loading model weights onto CUDA so the dynamic ceiling
    # reflects true available GPU headroom (rather than subtracting our own model twice!).
    pre_load_free_vram_gib: float | None = None
    if dev == "cuda":
        torch.cuda.empty_cache()
        free_b, _ = torch.cuda.mem_get_info(0)
        pre_load_free_vram_gib = round(free_b / (1024**3), 3)

    kernels = detect_a100_kernels()
    load_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
    }
    if dev == "cuda":
        load_kwargs["device_map"] = {"": 0}
        if kernels.flash_attention_2_available:
            load_kwargs["attn_implementation"] = "flash_attention_2"

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # Inspect module tree BEFORE wrapping with PEFT so exclude_modules comes from real architecture
    tree = inspect_module_tree(model)
    if use_lora_for_smoke:
        from peft import LoraConfig, get_peft_model  # type: ignore

        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_r * 2,
            target_modules=tree["verified_lora_target_leaf_names"] or "all-linear",
            exclude_modules=tree["verified_exclude_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

    report = run_model_preflight_on_module(
        model_id=model_id,
        model=model,
        config_dict={
            "model_type": cfg_dict.get("model_type", text_cfg.get("model_type", "unknown")),
            "num_hidden_layers": text_cfg.get("num_hidden_layers"),
            "hidden_size": text_cfg.get("hidden_size"),
            "vocab_size": text_cfg.get("vocab_size", len(tokenizer)),
        },
        hf_revision_sha=ident["hf_revision_sha"],
        license_name=ident["license"],
        tokenizer_vocab_size=len(tokenizer),
        has_chat_template=bool(getattr(tokenizer, "chat_template", None)),
        device=dev,
        smoke_seq_len=256,
        run_pilot=run_pilot,
        pilot_seq_lens=pilot_seq_lens or [2048, 4096],
        pilot_steps=pilot_steps,
        minimum_free_vram_gib=minimum_free_vram_gib,
        safety_margin_gib=safety_margin_gib,
        runtime_free_vram_override_gib=pre_load_free_vram_gib,
    )
    # Preserve pre-PEFT inspection fields cleanly
    report.vision_modules_detected = tree["vision_modules_detected"]
    report.verified_exclude_modules = tree["verified_exclude_modules"]
    report.verified_lora_target_leaf_names = tree["verified_lora_target_leaf_names"]
    report.total_params_billions = tree["total_params_billions"]

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if output_json:
        out = Path(output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report
