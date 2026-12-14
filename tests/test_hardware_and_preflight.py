"""Tests for Hardware Gate, Dynamic Pilot Admission Formula, and 6-Step Model Preflight Gate (NB00)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinical_biomed_nlp.preflight.model_gate import (
    inspect_module_tree,
    run_model_preflight_on_module,
)
from clinical_biomed_nlp.utils.hardware import (
    ResourceMonitor,
    evaluate_pilot_admission,
    select_hardware_profile_name,
    verify_hardware_environment,
)


class _DummyGatedDeltaNetLayer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.in_proj_qkvz = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(nn.functional.silu(self.in_proj_qkvz(x)))


class _DummyFullAttnLayer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.o_proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))


class _SyntheticHybridQwen35Model(nn.Module):
    """Lightweight multimodal hybrid model mimicking Qwen3.5 (vision_tower + merger + DeltaNet + FullAttn)."""

    def __init__(self, vocab_size: int = 64, d: int = 32) -> None:
        super().__init__()
        self.vision_tower = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.merger = nn.Linear(d, d)
        self.embed_tokens = nn.Embedding(vocab_size, d)
        self.linear_attn = _DummyGatedDeltaNetLayer(d)
        self.self_attn = _DummyFullAttnLayer(d)
        self.gate_proj = nn.Linear(d, d)
        self.up_proj = nn.Linear(d, d)
        self.down_proj = nn.Linear(d, d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        x = x + self.linear_attn(x)
        x = x + self.self_attn(x)
        x = x + self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))
        return self.lm_head(x)


class TestHardwareAndModelPreflight(unittest.TestCase):
    def test_profile_selection_boundaries(self) -> None:
        self.assertEqual(select_hardware_profile_name(79.15, True), ("profile_a100_80gb", "PASS"))
        self.assertEqual(select_hardware_profile_name(39.5, True), ("profile_a100_40gb", "WARN_FALLBACK_40GB"))
        self.assertEqual(
            select_hardware_profile_name(24.0, True),
            ("under_spec_benchmark_only", "WARN_UNDER_SPEC_BENCHMARK_ONLY"),
        )
        self.assertEqual(select_hardware_profile_name(0.0, False), ("cpu_only", "CPU_ONLY"))

    def test_dynamic_pilot_admission_formula(self) -> None:
        # Case 1: Clean 80GB pass (70.5 <= 79.0 - 6.0 = 73.0)
        ok = evaluate_pilot_admission(
            workload_tag="qwen35_27b_seq4096",
            model_id="Qwen/Qwen3.5-27B",
            seq_len=4096,
            batch_size=1,
            pilot_steps_requested=20,
            pilot_steps_completed=20,
            runtime_free_vram_gib=79.0,
            minimum_free_vram_gib=72.0,
            safety_margin_gib=6.0,
            peak_vram_allocated_gib=65.2,
            peak_vram_reserved_gib=70.5,
            no_oom=True,
            optimizer_step_succeeds=True,
        )
        self.assertTrue(ok.passed)
        self.assertEqual(ok.role, "admission_gate_only_not_full_training_guarantee")
        self.assertAlmostEqual(ok.effective_ceiling_gib, 73.0, places=2)

        # Case 2: Fails when reserved exceeds dynamic ceiling (73.5 > 79.0 - 6.0)
        over_margin = evaluate_pilot_admission(
            workload_tag="qwen35_27b_seq8192",
            model_id="Qwen/Qwen3.5-27B",
            seq_len=8192,
            batch_size=1,
            pilot_steps_requested=20,
            pilot_steps_completed=20,
            runtime_free_vram_gib=79.0,
            minimum_free_vram_gib=72.0,
            safety_margin_gib=6.0,
            peak_vram_allocated_gib=68.0,
            peak_vram_reserved_gib=73.5,
            no_oom=True,
            optimizer_step_succeeds=True,
        )
        self.assertFalse(over_margin.passed)
        self.assertIn("peak_reserved", over_margin.rejection_reason or "")

        # Case 3: Fails when host free VRAM is below minimum_free_vram_gib (shared GPU)
        low_free = evaluate_pilot_admission(
            workload_tag="qwen35_9b_fullft",
            model_id="Qwen/Qwen3.5-9B",
            seq_len=4096,
            batch_size=1,
            pilot_steps_requested=20,
            pilot_steps_completed=20,
            runtime_free_vram_gib=60.0,
            minimum_free_vram_gib=72.0,
            safety_margin_gib=6.0,
            peak_vram_allocated_gib=48.0,
            peak_vram_reserved_gib=50.0,
            no_oom=True,
            optimizer_step_succeeds=True,
        )
        self.assertFalse(low_free.passed)
        self.assertIn("minimum_free_vram_gib", low_free.rejection_reason or "")

        # Case 4: Fails on OOM or failed optimizer step
        oom = evaluate_pilot_admission(
            workload_tag="qwen35_27b_seq16384",
            model_id="Qwen/Qwen3.5-27B",
            seq_len=16384,
            batch_size=1,
            pilot_steps_requested=20,
            pilot_steps_completed=3,
            runtime_free_vram_gib=79.0,
            minimum_free_vram_gib=72.0,
            safety_margin_gib=6.0,
            peak_vram_allocated_gib=77.0,
            peak_vram_reserved_gib=78.5,
            no_oom=False,
            optimizer_step_succeeds=False,
        )
        self.assertFalse(oom.passed)
        self.assertIn("OutOfMemoryError", oom.rejection_reason or "")

    def test_six_step_model_preflight_on_synthetic_hybrid_qwen35(self) -> None:
        model = _SyntheticHybridQwen35Model(vocab_size=64, d=32)
        tree = inspect_module_tree(model)
        self.assertTrue(tree["has_hybrid_linear_or_deltanet_layers"])
        self.assertTrue(tree["has_full_attention_layers"])
        self.assertIn("vision_tower", tree["vision_modules_detected"])
        self.assertIn("merger", tree["vision_modules_detected"])
        self.assertIn("vision_tower", tree["verified_exclude_modules"])
        self.assertIn("merger", tree["verified_exclude_modules"])
        self.assertIn("lm_head", tree["verified_exclude_modules"])
        self.assertIn("in_proj_qkvz", tree["verified_lora_target_leaf_names"])
        self.assertIn("q_proj", tree["verified_lora_target_leaf_names"])
        self.assertNotIn("lm_head", tree["verified_lora_target_leaf_names"])

        report = run_model_preflight_on_module(
            model_id="Qwen/Qwen3.5-9B-synthetic-test",
            model=model,
            config_dict={"model_type": "qwen3_5", "num_hidden_layers": 2, "hidden_size": 32, "vocab_size": 64},
            hf_revision_sha="deadbeef1234567890",
            license_name="apache-2.0",
            tokenizer_vocab_size=64,
            has_chat_template=True,
            device="cpu",
            smoke_seq_len=16,
            run_pilot=True,
            pilot_seq_lens=[16, 32],
            pilot_steps=2,
            minimum_free_vram_gib=0.0,
            safety_margin_gib=0.0,
            runtime_free_vram_override_gib=80.0,
        )
        self.assertEqual(report.overall_gate_status, "PASS", f"Failures: {report.failure_reasons}")
        self.assertTrue(report.smoke_test_passed)
        self.assertTrue(report.smoke_weights_updated)
        self.assertEqual(len(report.pilot_results), 2)
        self.assertTrue(all(p.passed for p in report.pilot_results))
        # Confirm vision_tower parameters were automatically frozen
        for name, param in model.named_parameters():
            if name.startswith("vision_tower") or name.startswith("merger"):
                self.assertFalse(param.requires_grad, f"{name} should be frozen")

    def test_verify_hardware_and_resource_monitor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "hw.json"
            hw = verify_hardware_environment(output_json=out_json, work_dir=tmp)
            self.assertTrue(out_json.exists())
            self.assertGreaterEqual(hw.cpu_physical_cores, 1)
            self.assertGreater(hw.ram_total_gib, 0.0)
            with ResourceMonitor(interval_s=0.05) as mon:
                _ = torch.randn(64, 64) @ torch.randn(64, 64)
            stats = mon.summary()
            self.assertIn("peak_vram_allocated_gib", stats)
            self.assertIn("peak_vram_reserved_gib", stats)
            self.assertIn("energy_wh", stats)


if __name__ == "__main__":
    unittest.main()
