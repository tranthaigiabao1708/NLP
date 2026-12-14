"""Phase-2 unit & integrity tests: 3-Tier Evidence, Metric->Stat Mapping, Holm-Bonferroni, Media Kit, Scripts & NB00-NB08 AST."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_biomed_nlp.evaluation.metrics import (
    aggregate_ablation_a0_a6_summary,
    compare_ablation_metric,
    compute_cohens_kappa,
    evaluate_dual_track_predictions,
    holm_bonferroni_adjust,
    mcnemar_paired_test,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap_ci_and_test,
    recall_at_k,
    verify_citation_validity,
    verify_claim_faithfulness,
)
from clinical_biomed_nlp.showcase.media_kit import (
    CLINICAL_DISCLAIMER,
    build_nlp_demo_media_kit,
    render_showcase_html,
    verify_submission_rubric,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


class TestEvaluationStatsMediaKitAndNotebooks(unittest.TestCase):
    def test_ranking_metrics_and_strict_stat_test_mapping(self) -> None:
        qrels = {"d1": 2.0, "d3": 1.0}
        self.assertAlmostEqual(ndcg_at_k(["d1", "d2", "d3"], qrels, k=3), 0.96394, places=4)
        self.assertEqual(mrr_at_k(["d2", "d1"], qrels, k=10), 0.5)
        self.assertEqual(recall_at_k(["d1", "d2"], qrels, k=2), 0.5)

        # Metric -> Statistical Test mapping:
        # 1) Binary Accuracy -> McNemar primary + Paired Bootstrap CI
        cmp_acc = compare_ablation_metric("accuracy", [0, 0, 1, 0, 0, 0, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1, 1, 0])
        self.assertEqual(cmp_acc["primary_test"], "mcnemar_exact_two_sided")
        self.assertLess(cmp_acc["p_value"], 0.05)

        # 2) Ranking NDCG@10 -> Query-level Paired Bootstrap ONLY (NEVER McNemar!)
        cmp_ndcg = compare_ablation_metric("ndcg@10", [0.40, 0.45, 0.50, 0.42, 0.48], [0.65, 0.70, 0.75, 0.68, 0.72])
        self.assertEqual(cmp_ndcg["primary_test"], "paired_bootstrap_query_level")
        self.assertNotIn("mcnemar", cmp_ndcg)
        self.assertGreater(cmp_ndcg["paired_bootstrap"]["delta_b_minus_a"], 0.20)

        # Holm-Bonferroni monotonicity & step-down adjustment
        adj = holm_bonferroni_adjust([0.005, 0.02, 0.04, 0.25])
        self.assertEqual(adj, [0.02, 0.06, 0.08, 0.25])
        self.assertEqual(compute_cohens_kappa([1, 1, 0, 0], [1, 1, 0, 0]), 1.0)
        self.assertEqual(mcnemar_paired_test([1, 0], [1, 0])["p_value"], 1.0)
        self.assertEqual(paired_bootstrap_ci_and_test([0.5, 0.5], [0.5, 0.5], n_resamples=200)["delta_b_minus_a"], 0.0)

    def test_three_tier_evidence_separates_valid_quote_from_unfaithful_claim(self) -> None:
        docs = {"PMID:99": "The randomized trial found no benefit and increased adverse events with drug X."}
        cites = [{"doc_id": "PMID:99", "verbatim_quote": "found no benefit and increased adverse events with drug X"}]

        # Tier 1: Exact quote EXISTS -> PASS
        t1 = verify_citation_validity(cites, docs)
        self.assertTrue(t1["exact_all_valid"])

        # Tier 2: Model contradicts the quote ("significantly reduced mortality, recommended") -> MUST FAIL!
        t2_bad = verify_claim_faithfulness("Drug X is effective and recommended as it significantly reduced mortality.", [docs["PMID:99"]])
        self.assertTrue(t2_bad["polarity_contradiction"])
        self.assertFalse(t2_bad["faithful"])

        t2_good = verify_claim_faithfulness("Drug X showed no benefit and increased adverse events in the randomized trial.", [docs["PMID:99"]])
        self.assertFalse(t2_good["polarity_contradiction"])
        self.assertTrue(t2_good["faithful"])

    def test_dual_track_eval_and_ablation_a0_a6_aggregation(self) -> None:
        cases = [
            {
                "case_id": "a1",
                "eval_track": "track_a_parametric_clinical_qa",
                "slice_tag": "MEDQA_USMLE_TEST",
                "gold_answer_choice": "a",
                "is_zero_day_specialty": False,
            },
            {
                "case_id": "b1",
                "eval_track": "track_b_grounded_biomedical_rag",
                "slice_tag": "PUBMEDQA_EXPERT_TEST",
                "question": "Does dexamethasone reduce mortality?",
                "context_docs": [{"doc_id": "PMID:1", "text": "Dexamethasone significantly reduced 28-day mortality."}],
                "gold_answer_choice": "yes",
                "gold_verdict": "SUPPORTED",
                "is_abstention_trap": False,
            },
            {
                "case_id": "b2_trap",
                "eval_track": "track_b_grounded_biomedical_rag",
                "slice_tag": "ABSTENTION_TRAP_NO_EVIDENCE",
                "question": "Does drug Z cure disease Q?",
                "context_docs": [{"doc_id": "PMID:2", "text": "Unrelated cardiology study about blood pressure."}],
                "gold_answer_choice": "abstain",
                "gold_verdict": "ABSTAIN_INSUFFICIENT_EVIDENCE",
                "is_abstention_trap": True,
                "abstention_subtype": "no_evidence",
            },
        ]
        preds_a0 = {
            "a1": {"json_schema_valid": True, "model_output": {"answer_choice": "b", "confidence": 0.9}},
            "b1": {"json_schema_valid": True, "model_output": {"answer_choice": "no", "verdict": "REFUTED", "abstain_flag": False, "clinical_rationale": "Wrong", "citations": []}},
            "b2_trap": {"json_schema_valid": True, "model_output": {"answer_choice": "yes", "verdict": "SUPPORTED", "abstain_flag": False, "clinical_rationale": "Hallucinated", "citations": []}},
        }
        preds_a5 = {
            "a1": {"json_schema_valid": True, "model_output": {"answer_choice": "a", "confidence": 0.85}},
            "b1": {
                "json_schema_valid": True,
                "model_output": {
                    "answer_choice": "yes",
                    "verdict": "SUPPORTED",
                    "abstain_flag": False,
                    "clinical_rationale": "Dexamethasone significantly reduced 28-day mortality.",
                    "citations": [{"doc_id": "PMID:1", "verbatim_quote": "Dexamethasone significantly reduced 28-day mortality."}],
                },
            },
            "b2_trap": {
                "json_schema_valid": True,
                "model_output": {
                    "answer_choice": "abstain",
                    "verdict": "ABSTAIN_INSUFFICIENT_EVIDENCE",
                    "abstain_flag": True,
                    "clinical_rationale": "Insufficient evidence.",
                    "citations": [],
                },
            },
        }
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            r0 = evaluate_dual_track_predictions(cases, preds_a0, output_dir=root / "a0_base_qwen35_9b")
            r5 = evaluate_dual_track_predictions(cases, preds_a5, output_dir=root / "qwen35_9b_sft_dpo_grounded")

            self.assertEqual(len(r0["sample_size_warnings"]), 1)  # PubMedQA small N warning present!
            self.assertEqual(r0["track_b_grounded_biomedical_rag"]["total_asymmetric_safety_cost_20_10_1"], 40.0)
            self.assertEqual(r5["track_b_grounded_biomedical_rag"]["total_asymmetric_safety_cost_20_10_1"], 0.0)
            self.assertEqual(r5["track_b_grounded_biomedical_rag"]["abstention_recall"], 1.0)

            agg = aggregate_ablation_a0_a6_summary(
                locked_eval_root=root,
                baseline_run_id="a0_base_qwen35_9b",
                retrieval_eval_json=root / "nonexistent_a6.json",
                output_json=root / "ablation_a0_a6_summary.json",
            )
            self.assertEqual(len(agg["runs_included"]), 2)
            self.assertEqual(agg["multiple_comparison_correction"], "holm_bonferroni")
            self.assertTrue((root / "ablation_a0_a6_summary.json").exists())

    def test_showcase_html_hype_lint_and_rubric(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            art = Path(td)
            html_out = render_showcase_html(
                [{"case_id": "s1", "question": "Does treatment help?", "left_output": "Base", "right_output": "Aligned"}],
                ["chart_1_a100_speedup_and_vllm_hbm2e.png"],
                art / "showcase.html",
                beginner_context={
                    "hardware_profile": {"gpu_name": "NVIDIA A100 80GB PCIe", "vram_total_gib": 80.0},
                    "bench_gpu": {"kernel_ablation": [{"variant": "bf16_fa2_fla_liger", "status": "OK", "tokens_per_sec": 2200.0, "seq_len": 2048, "mean_step_ms": 900.0}]},
                    "bench_cpu": {"kernel_ablation": [{"variant": "cpu_fp32_fair_all_cores", "status": "OK", "tokens_per_sec": 22.0, "seq_len": 512, "mean_step_ms": 23000.0}]},
                },
            )
            text = html_out.read_text(encoding="utf-8")
            self.assertIn(CLINICAL_DISCLAIMER, text)
            self.assertIn("100.0&times; nhanh hơn CPU", text)
            self.assertIn("Từ điển nhanh 60 giây", text)
            self.assertIn("Qwen3.5-27B", text)

            # AI-hype string MUST trigger ValueError!
            with self.assertRaises(ValueError):
                render_showcase_html(
                    [{"case_id": "s2", "question": "AI Doctor magic?", "left_output": "x", "right_output": "y"}],
                    [],
                    art / "bad.html",
                )

            rubric_empty = verify_submission_rubric(art)
            self.assertEqual(rubric_empty["rubric_categories_total"], 10)
            self.assertFalse(rubric_empty["all_passed"])

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib not installed in local CPU test env")
    def test_build_full_media_kit_zip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            summary = build_nlp_demo_media_kit(artifacts_root=td)
            self.assertEqual(len(summary["charts"]), 5)
            self.assertTrue(Path(summary["zip_path"]).exists())

    def test_all_9_notebooks_and_all_cli_scripts_valid_syntax_and_lf_shell(self) -> None:
        expected_nbs = [
            "NB00_env_and_model_preflight.ipynb",
            "NB01_data_audit_and_anti_leakage.ipynb",
            "NB02_retrieval_embedding_reranking.ipynb",
            "NB03_llm_sft_lora_and_qlora.ipynb",
            "NB04_full_ft_and_gpu_optimization.ipynb",
            "NB05_dpo_alignment_and_abstention.ipynb",
            "NB06_evaluation_benchmark_and_error_analysis.ipynb",
            "NB07_showcase_and_media_kit.ipynb",
            "NB08_multimodal_clinical_vlm.ipynb",
        ]
        for nb_name in expected_nbs:
            nb_path = REPO_ROOT / "notebooks" / nb_name
            self.assertTrue(nb_path.exists(), f"Missing notebook: {nb_name}")
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb.get("nbformat"), 4)
            code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
            self.assertGreaterEqual(len(code_cells), 2, f"Notebook {nb_name} too sparse")
            for idx, cell in enumerate(code_cells):
                src = "".join(cell.get("source", []))
                tree = ast.parse(src, filename=f"{nb_name}#cell{idx}")
                # Verify every `from clinical_biomed_nlp... import ...` actually exists in src/!
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("clinical_biomed_nlp"):
                        mod = importlib.import_module(node.module)
                        for alias in node.names:
                            self.assertTrue(
                                hasattr(mod, alias.name),
                                f"Broken import in {nb_name}#cell{idx}: {node.module}.{alias.name}",
                            )

        # Verify all Python CLI scripts parse cleanly AND have valid clinical_biomed_nlp imports
        py_scripts = sorted((REPO_ROOT / "scripts").glob("*.py"))
        self.assertGreaterEqual(len(py_scripts), 10)
        for sp in py_scripts:
            tree = ast.parse(sp.read_text(encoding="utf-8"), filename=str(sp.name))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("clinical_biomed_nlp"):
                    mod = importlib.import_module(node.module)
                    for alias in node.names:
                        self.assertTrue(
                            hasattr(mod, alias.name),
                            f"Broken import in {sp.name}: {node.module}.{alias.name}",
                        )

        # Verify all shell scripts have Unix LF endings (no Windows \r\n CRLF!)
        for sh in sorted((REPO_ROOT / "scripts").glob("*.sh")):
            raw = sh.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"Shell script {sh.name} contains Windows CRLF (\\r\\n)!")


if __name__ == "__main__":
    unittest.main()
