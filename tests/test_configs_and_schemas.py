"""Tests for Spec v2.1 YAML configs, Pydantic schemas, and Notebook NB00/NB01 syntax integrity."""

from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinical_biomed_nlp.schemas import (
    CheckpointMeta,
    CitationItem,
    ClinicalInferenceResult,
    ClinicalModelOutput,
    DpoStep0ParityCheck,
)
from clinical_biomed_nlp.utils.config import load_project_config, load_yaml


class TestConfigsSchemasAndNotebooks(unittest.TestCase):
    def test_all_yaml_configs_load_and_preserve_v21_invariants(self) -> None:
        base = load_yaml(ROOT / "configs/base.yaml")
        self.assertEqual(base["project"]["spec_version"], "2.1")
        self.assertTrue(base["sources"]["pubmedqa"]["sub_splits_policy"]["pqa_unlabeled"]["never_in_sft"])
        self.assertTrue(base["split_policy"]["block_locked_test_access_in_interactive_ui"])
        self.assertFalse(base["evaluation_tracks"]["track_a_parametric_clinical_qa"]["require_trec_covid_pmid_citation"])
        stat = base["evaluation_tracks"]["statistical_rigor"]
        self.assertEqual(stat["multiple_comparison_correction"], "holm_bonferroni")
        self.assertEqual(stat["bootstrap_resamples_quick"], 1000)
        self.assertEqual(stat["bootstrap_resamples_final_report"], 10000)
        self.assertIn("never_mcnemar", stat["metric_to_test_mapping"]["ranking_ndcg10_mrr_recall_k"])

        merged = load_project_config(
            ROOT / "configs/base.yaml",
            hardware_path=ROOT / "configs/hardware/profile_a100_80gb.yaml",
            experiment_path=ROOT / "configs/experiments/e2_qwen35_27b_dpo_antihallucination.yaml",
        )
        self.assertFalse(merged["hardware"]["workloads"]["qwen35_9b_full_ft_bf16"]["standard_fp32_adamw_allowed"])
        self.assertEqual(
            merged["experiment"]["reference_model_protocol"]["primary_strategy"],
            "merge_sft_then_fresh_dpo_lora",
        )

    def test_pydantic_contracts_track_a_and_track_b(self) -> None:
        meta = CheckpointMeta(
            run_id="qwen35_9b_sft_dpo_grounded",
            curriculum_tier="level2_advanced",
            base_model_id="Qwen/Qwen3.5-9B",
            base_model_revision_sha="abc123456789",
            training_stage="sft_merged_plus_dpo",
            dpo_reference_checkpoint_sha256="0" * 64,
            dpo_step0_parity_check=DpoStep0ParityCheck(
                dtype="bfloat16",
                attention_backend="flash_attention_2_plus_fla",
                max_abs_error=0.002,
                mean_abs_error=0.0003,
                cosine_similarity=0.99999,
                kl_divergence=0.00001,
                preflight_tolerance_passed=True,
            ),
            excluded_modules_verified=["lm_head", "merger", "vision_tower"],
            weights_sha256="1" * 64,
            trained_at_utc="2026-12-11T00:00:00+00:00",
            trained_on_device="NVIDIA A100 80GB PCIe",
            vram_total_gib=79.15,
            peak_vram_allocated_gib=24.2,
            peak_vram_reserved_gib=27.8,
            precision="bfloat16",
            kernels_verified={"transformers_version": "5.25.1", "bf16_supported": True},
            split_manifest_sha256="2" * 64,
            global_specialty_exclusion_sha256="3" * 64,
        )
        self.assertEqual(meta.spec_version, "2.1")

        res_b = ClinicalInferenceResult(
            eval_track="track_b_grounded_biomedical_rag",
            case_id="CDS-TEST-B-001",
            checkpoint_run_id=meta.run_id,
            device_active="cuda:0",
            model_output=ClinicalModelOutput(
                eval_track="track_b_grounded_biomedical_rag",
                verdict="SUPPORTED_YES",
                answer_choice="yes",
                clinical_rationale="Supported by trial outcomes [PMID_1001].",
                citations=[
                    CitationItem(
                        doc_id="PMID_1001",
                        verbatim_quote="Mortality decreased significantly.",
                        exact_substring_valid=True,
                        fuzzy_match_ratio=1.0,
                    )
                ],
                evidence_sufficiency="SUFFICIENT",
                abstain_flag=False,
                confidence=0.92,
            ),
        )
        self.assertEqual(res_b.schema_version, "clinical_cds_v2")
        self.assertTrue(res_b.model_output.citations[0].exact_substring_valid)

    def test_nb00_and_nb01_valid_json_and_python_syntax(self) -> None:
        for nb_name in (
            "NB00_env_and_model_preflight.ipynb",
            "NB01_data_audit_and_anti_leakage.ipynb",
        ):
            nb_path = ROOT / "notebooks" / nb_name
            self.assertTrue(nb_path.exists(), f"Missing notebook {nb_path}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
            self.assertGreaterEqual(len(code_cells), 3)
            for idx, cell in enumerate(code_cells):
                src = "".join(cell["source"])
                ast.parse(src, filename=f"{nb_name}#cell{idx}")


if __name__ == "__main__":
    unittest.main()
