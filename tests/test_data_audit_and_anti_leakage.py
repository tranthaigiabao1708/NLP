"""Tests for 8-Point Quality Audit, Cross-Dataset Specialty Exclusion, Anti-Leakage & Locked Test Guard (NB01)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinical_biomed_nlp.data.anti_leakage import (
    apply_global_specialty_exclusion,
    build_unified_anti_leakage_splits,
    load_evaluation_split,
    purge_leaked_duplicates,
    stratified_split_pubmedqa_labeled,
)
from clinical_biomed_nlp.data.quality_audit import (
    audit_and_clean_datasets,
    evaluate_dpo_manual_audit_gate,
)
from clinical_biomed_nlp.utils.config import load_yaml
from clinical_biomed_nlp.utils.reproducibility import sha256_text


def _make_medmcqa(i: int, subject: str, question: str | None = None, valid: bool = True) -> dict:
    q = question or f"Clinical vignette {i} regarding {subject} management and diagnosis in adult patients?"
    return {
        "case_id": f"MEDMCQA-{i}",
        "eval_track": "track_a_parametric_clinical_qa",
        "source_dataset": "openlifescienceai/medmcqa",
        "source_license": "Apache-2.0",
        "data_tier": "human_exam_curated",
        "origin_split": "train",
        "medical_specialty": subject,
        "question": q if valid else "",
        "options": {"A": "Option A", "B": "Option B", "C": "Option C", "D": "Option D"},
        "context_docs": [],
        "pmids": [],
        "gold_verdict": "SUPPORTED_OPTION",
        "gold_answer_choice": "A" if valid else "Z",
        "gold_rationale": "Standard clinical guideline rationale.",
        "gold_evidence_spans": [],
        "case_sha256": sha256_text(q),
    }


def _make_pubmedqa(i: int, sub_cfg: str, decision: str = "yes", text_override: str | None = None) -> dict:
    tier_map = {
        "pqa_artificial": "synthetic_heuristic",
        "pqa_labeled": "expert_clinician_annotated",
        "pqa_unlabeled": "unlabeled_abstracts",
    }
    ctx = text_override or (
        f"Randomized clinical trial number {i} enrolled 320 surgical patients to evaluate postoperative outcomes, "
        f"infections, hospital stay duration, and 30-day readmission rates across tertiary care centers."
    )
    q = f"Does surgical protocol {i} reduce 30-day postoperative readmission rates in adult patients?"
    return {
        "case_id": f"PQA-{sub_cfg}-{i}",
        "eval_track": "track_b_grounded_biomedical_rag",
        "source_dataset": f"qiaojin/PubMedQA:{sub_cfg}",
        "source_license": "MIT",
        "data_tier": tier_map[sub_cfg],
        "origin_split": sub_cfg,
        "medical_specialty": None,
        "question": q,
        "options": {"yes": "Yes", "no": "No", "maybe": "Maybe"},
        "context_docs": [{"doc_id": f"PMID_{sub_cfg}_{i}", "text": ctx}],
        "pmids": [f"PMID_{sub_cfg}_{i}"],
        "gold_verdict": "SUPPORTED_YES" if decision == "yes" else ("SUPPORTED_NO" if decision == "no" else "ABSTAIN_INSUFFICIENT_EVIDENCE"),
        "gold_answer_choice": decision if sub_cfg != "pqa_unlabeled" else "",
        "gold_rationale": "Evidence summary.",
        "gold_evidence_spans": [ctx],
        "case_sha256": sha256_text(f"{q} || {ctx}"),
    }


class TestDataAuditAndAntiLeakage(unittest.TestCase):
    def test_eight_point_quality_audit_and_unlabeled_blocking(self) -> None:
        raw = {
            "medmcqa": [
                _make_medmcqa(1, "Medicine"),
                _make_medmcqa(2, "Surgery", valid=False),  # invalid QA
                {**_make_medmcqa(3, "Pediatrics"), "gold_answer_choice": "E"},  # inconsistent label
            ],
            "pubmedqa_pqa_artificial": [
                _make_pubmedqa(1, "pqa_artificial", "yes"),
                {**_make_pubmedqa(2, "pqa_artificial", "yes"), "context_docs": [{"doc_id": "X", "text": "Too short"}]},
            ],
            "pubmedqa_pqa_labeled": [_make_pubmedqa(10, "pqa_labeled", "maybe")],
            "pubmedqa_pqa_unlabeled": [
                _make_pubmedqa(100, "pqa_unlabeled", ""),
                _make_pubmedqa(101, "pqa_unlabeled", ""),
            ],
        }
        dpo_pairs = [
            {"prompt": "Q1", "chosen": "Grounded answer", "rejected": "Hallucinated answer"},
            {"prompt": "Q1", "chosen": "Hallucinated answer", "rejected": "Grounded answer"},  # contradictory!
            {"prompt": "Q2", "chosen": "Same text", "rejected": "Same text"},  # duplicate chosen==rejected!
        ]
        cleaned, report = audit_and_clean_datasets(raw, dpo_pairs=dpo_pairs)
        self.assertTrue(report.audit_passed)
        self.assertEqual(report.invalid_samples_removed["medmcqa"], 1)
        self.assertEqual(report.label_consistency_errors_removed["medmcqa"], 1)
        self.assertEqual(report.empty_or_short_context_removed["pubmedqa_pqa_artificial"], 1)
        self.assertEqual(len(cleaned["pubmedqa_pqa_unlabeled"]), 0)
        self.assertEqual(report.pubmedqa_three_way_separation["pqa_unlabeled"]["cleaned_sft_count"], 0)
        self.assertEqual(report.dpo_duplicate_or_contradictory_removed, 2)

    def test_manual_dpo_audit_error_gate(self) -> None:
        clean_50 = [{"chosen": "Grounded response", "rejected": "Unsupported claim"} for _ in range(50)]
        res_ok = evaluate_dpo_manual_audit_gate(clean_50)
        self.assertTrue(res_ok["gate_passed"])
        self.assertEqual(res_ok["action"], "PROCEED_TO_DPO_TRAINING")

        # Inject 10/50 = 20% defective pairs (> 15% systematic abort threshold)
        bad_50 = list(clean_50)
        for i in range(4):
            bad_50[i] = {**bad_50[i], "label_inverted": True}
        for i in range(4, 10):
            bad_50[i] = {**bad_50[i], "both_wrong_or_unsupported": True}
        res_bad = evaluate_dpo_manual_audit_gate(bad_50)
        self.assertFalse(res_bad["gate_passed"])
        self.assertEqual(res_bad["label_inversion_rate"], 0.08)
        self.assertEqual(res_bad["both_wrong_or_unsupported_rate"], 0.12)
        self.assertEqual(res_bad["action"], "ABORT_AND_FIX_PREFERENCE_GENERATION_PIPELINE")

    def test_cross_dataset_global_specialty_exclusion(self) -> None:
        # Pharmacology & Psychiatry appear BOTH in MedMCQA metadata AND in PubMedQA free text!
        pool = {
            "medmcqa": [
                _make_medmcqa(1, "Medicine"),
                _make_medmcqa(2, "Pharmacology"),
                _make_medmcqa(3, "Forensic Medicine"),
            ],
            "pubmedqa_pqa_artificial": [
                _make_pubmedqa(1, "pqa_artificial", "yes"),
                _make_pubmedqa(
                    2,
                    "pqa_artificial",
                    "yes",
                    text_override=(
                        "This pharmacology trial measured cytochrome p450 clearance rate, warfarin drug interaction, "
                        "bioavailability, and half-life toxicity across 200 elderly volunteers."
                    ),
                ),
            ],
            "ragbench_biomed": [
                _make_pubmedqa(
                    3,
                    "pqa_artificial",
                    "no",
                    text_override=(
                        "A psychiatry cohort of schizophrenia and bipolar disorder patients receiving antipsychotic "
                        "and lithium therapy under DSM-5 diagnostic criteria."
                    ),
                ),
            ],
        }
        kept, zd_medmcqa, excl = apply_global_specialty_exclusion(
            pool, held_out_keywords=["pharmacology", "psychiatry", "forensic"]
        )
        self.assertEqual(len(kept["medmcqa"]), 1)
        self.assertEqual(len(zd_medmcqa), 2)
        # Crucially, PubMedQA & RAGBench specialty leaks were ALSO purged!
        self.assertEqual(len(kept["pubmedqa_pqa_artificial"]), 1)
        self.assertEqual(len(kept["ragbench_biomed"]), 0)
        self.assertEqual(excl.excluded_counts_by_dataset["pubmedqa_pqa_artificial"], 1)
        self.assertEqual(excl.excluded_counts_by_dataset["ragbench_biomed"], 1)

    def test_three_tier_dedup_and_stratified_split_and_locked_guard(self) -> None:
        base_q = (
            "A 62 year old male presents to the emergency department with crushing substernal chest pain radiating "
            "to the left arm and ST segment elevation in leads V1 through V4. What is the immediate first line management?"
        )
        near_dup_q = (
            "A 62 year old male presents to the emergency department with crushing substernal chest pain radiating "
            "to the left arm and ST segment elevation in leads V1 through V4. What is the initial first line management?"
        )
        protected = [_make_medmcqa(1, "Medicine", question=base_q)]
        candidates = [
            # Tier 1 exact match
            _make_medmcqa(10, "Medicine", question=base_q),
            # Tier 2 MinHash near-duplicate (1 word edited in 36-word vignette -> Jaccard ~0.91 >= 0.85)
            _make_medmcqa(11, "Medicine", question=near_dup_q),
            # Clean distinct question
            _make_medmcqa(12, "Surgery", question="Which abdominal incision minimizes risk of incisional hernia during elective laparoscopic cholecystectomy?"),
        ]
        clean, counts = purge_leaked_duplicates(protected, candidates)
        self.assertEqual(len(clean), 1)
        self.assertEqual(clean[0]["case_id"], "MEDMCQA-12")
        self.assertEqual(counts["tier1_exact_sha256_or_pmid"], 1)
        self.assertEqual(counts["tier2_minhash_jaccard"], 1)

        # Stratified PubMedQA Labeled split check (50 yes / 30 no / 20 maybe -> 100 items)
        pqa_labeled = (
            [_make_pubmedqa(i, "pqa_labeled", "yes") for i in range(50)]
            + [_make_pubmedqa(50 + i, "pqa_labeled", "no") for i in range(30)]
            + [_make_pubmedqa(80 + i, "pqa_labeled", "maybe") for i in range(20)]
        )
        val_r, show_r, lock_r, dist = stratified_split_pubmedqa_labeled(pqa_labeled)
        self.assertEqual(len(val_r) + len(show_r) + len(lock_r), 100)
        # All 3 partitions contain all 3 labels (yes/no/maybe)
        for part_name in ("val_calib", "showcase_pool", "locked_test"):
            self.assertEqual(set(dist[part_name].keys()), {"yes", "no", "maybe"})

        # Full end-to-end unified split + Locked Test Guard test
        base_cfg = load_yaml(ROOT / "configs/base.yaml")
        cleaned_all = {
            "medmcqa": [_make_medmcqa(i, "Medicine") for i in range(40)]
            + [_make_medmcqa(100 + i, "Pharmacology") for i in range(12)],
            "pubmedqa_pqa_artificial": [_make_pubmedqa(200 + i, "pqa_artificial", "yes") for i in range(20)],
            "pubmedqa_pqa_labeled": pqa_labeled,
            "pubmedqa_pqa_unlabeled": [],
            "ragbench_biomed": [
                {**_make_pubmedqa(300 + i, "pqa_artificial", "yes"), "origin_split": "test", "source_dataset": "galileo-ai/ragbench:covidqa"}
                for i in range(6)
            ],
            "medqa_usmle": [
                {**_make_medmcqa(400 + i, "Medicine"), "source_dataset": "GBaker/MedQA-USMLE-4-options", "data_tier": "expert_licensing_exam"}
                for i in range(10)
            ],
        }
        trec_corpus = [
            {"doc_id": f"CORD19_{i}", "text": f"Biomedical literature abstract {i} evaluating respiratory viral immunity and vaccine efficacy in cohorts."}
            for i in range(60)
        ]

        with tempfile.TemporaryDirectory() as tmp:
            manifest = build_unified_anti_leakage_splits(
                cleaned_all,
                trec_covid_corpus=trec_corpus,
                base_cfg=base_cfg,
                manifests_dir=tmp,
                mode="pilot_and_core",
                seed=42,
            )
            self.assertTrue(all(manifest.leakage_invariants.values()))
            self.assertGreater(manifest.partition_counts["locked_test_track_b_abstention_traps"], 0)

            # Interactive UI CAN read Showcase Pool
            show_cases = load_evaluation_split(manifest.showcase_pool_path, is_interactive_ui=True)
            self.assertGreater(len(show_cases), 0)

            # Interactive UI is STRICTLY BLOCKED from Locked Test!
            with self.assertRaises(PermissionError):
                load_evaluation_split(manifest.locked_test_path, is_interactive_ui=True)

            # Official NB06 single-pass call succeeds
            lock_cases = load_evaluation_split(
                manifest.locked_test_path, is_interactive_ui=False, allow_locked_test=True
            )
            self.assertEqual(len(lock_cases), manifest.partition_counts["locked_test"])


if __name__ == "__main__":
    unittest.main()
