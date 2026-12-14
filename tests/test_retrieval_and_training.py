"""Phase-2 unit tests: Retrieval (BM25, FAISS/NumPy, Hard Negatives, A6), Prompts, SFT Guards & DPO Parity/Calibration."""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_biomed_nlp.retrieval.bm25_and_faiss import (
    BiomedicalVectorIndex,
    Bm25Retriever,
    ControlledRerankerA6,
    infonce_matryoshka_loss,
    mine_hard_negatives_train_only,
)
from clinical_biomed_nlp.training.dpo_alignment import (
    build_audited_dpo_preferences,
    calibrate_abstention_gate,
    verify_dpo_step0_logit_parity,
)
from clinical_biomed_nlp.training.prompts import (
    build_gold_target_json,
    format_track_b_prompt,
    parse_clinical_json_output,
)
from clinical_biomed_nlp.training.sft_trainer import build_sft_chat_example, train_qwen35_sft


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.proj = nn.Linear(dim, vocab)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        class _Out:
            def __init__(self, logits: torch.Tensor) -> None:
                self.logits = logits

        return _Out(self.proj(self.embed(input_ids)))


class TestRetrievalAndTraining(unittest.TestCase):
    def test_bm25_vector_index_and_train_only_hard_negative_guard(self) -> None:
        corpus = [
            {"doc_id": "d1", "title": "Dexamethasone COVID-19", "text": "Dexamethasone reduced 28-day mortality in hospitalized COVID-19 patients on oxygen."},
            {"doc_id": "d2", "title": "Hydroxychloroquine trial", "text": "Hydroxychloroquine showed no mortality benefit in hospitalized COVID-19 patients."},
            {"doc_id": "d3", "title": "Aspirin migraine", "text": "Aspirin is used for acute migraine headache relief in adults."},
            {"doc_id": "d4", "title": "Remdesivir trial", "text": "Remdesivir shortened time to recovery in hospitalized COVID-19 patients."},
        ]
        bm25 = Bm25Retriever(corpus)
        hits = bm25.search("dexamethasone mortality hospitalized COVID-19", top_k=3)
        self.assertEqual(hits[0]["doc_id"], "d1")

        # Vector index save + search
        rng = np.random.default_rng(7)
        vecs = rng.normal(size=(4, 16)).astype(np.float32)
        doc_ids = [d["doc_id"] for d in corpus]
        doc_texts = [f"{d['title']} {d['text']}" for d in corpus]
        idx = BiomedicalVectorIndex(doc_ids, doc_texts, vecs, use_gpu=False)
        top = idx.search_vectors(vecs[2], top_k=2)[0]
        self.assertEqual(top[0]["doc_id"], "d3")

        with tempfile.TemporaryDirectory() as td:
            saved = idx.save(td)
            self.assertTrue((saved / "index_meta.json").exists())
            self.assertTrue((saved / "embeddings.npy").exists())

        # Hard negative mining MUST raise ValueError if a forbidden eval/test query leaks in!
        with self.assertRaises(ValueError):
            mine_hard_negatives_train_only(
                train_queries=[{"query_id": "q_test", "question": "remdesivir recovery", "pmids": ["d4"]}],
                protected_test_query_ids={"q_test"},
                protected_test_query_hashes=set(),
                vector_index=idx,
                query_embeddings=vecs[3:4],
            )

        triplets = mine_hard_negatives_train_only(
            train_queries=[{"query_id": "q_train", "question": "dexamethasone mortality", "pmids": ["d1"]}],
            protected_test_query_ids={"q_test"},
            protected_test_query_hashes=set(),
            vector_index=idx,
            query_embeddings=vecs[0:1],
            num_negatives=2,
        )
        self.assertEqual(len(triplets), 1)
        self.assertNotIn("d1", triplets[0]["hard_negative_doc_ids"])

    def test_infonce_matryoshka_loss_and_controlled_reranker_a6(self) -> None:
        torch.manual_seed(42)
        q = torch.randn(4, 128)
        p = torch.randn(4, 128)
        loss = infonce_matryoshka_loss(q, p, temperature=0.2, matryoshka_dims=(32, 64, 128))
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss.item()), 0.0)

        # Controlled A6 ON vs OFF using deterministic mock scorer (no HF download needed)
        reranker = ControlledRerankerA6(
            model_id="Qwen/Qwen3-Reranker-4B",
            top_k_in=4,
            top_k_out=2,
            scorer_fn=lambda query, doc: 0.99 if "dexamethasone" in doc.lower() else 0.10,
        )
        pool = [
            {"doc_id": "d2", "text": "hydroxychloroquine no benefit", "bi_encoder_score": 0.8},
            {"doc_id": "d1", "text": "dexamethasone reduced mortality", "bi_encoder_score": 0.7},
        ]
        off_res = reranker.rerank("dexamethasone mortality", pool, reranker_enabled=False)
        on_res = reranker.rerank("dexamethasone mortality", pool, reranker_enabled=True)
        self.assertEqual(off_res[0]["doc_id"], "d2")
        self.assertEqual(on_res[0]["doc_id"], "d1")
        self.assertGreater(on_res[0]["reranker_score"], on_res[1]["reranker_score"])

    def test_prompts_and_json_parser_dual_track(self) -> None:
        rec = {
            "eval_track": "track_b_grounded_biomedical_rag",
            "question": "Does dexamethasone reduce mortality?",
            "context_docs": [{"doc_id": "PMID:1", "text": "Dexamethasone reduced mortality."}],
            "gold_evidence_spans": ["Dexamethasone reduced mortality."],
            "gold_answer_choice": "yes",
            "gold_verdict": "SUPPORTED_YES",
            "gold_rationale": "RCT confirmed lower 28-day mortality.",
            "is_abstention_trap": False,
        }
        prompt = format_track_b_prompt(rec)
        self.assertIn("[PMID:1]", prompt)
        chat = build_sft_chat_example(rec)
        self.assertEqual(len(chat["messages"]), 3)
        target_json = build_gold_target_json(rec)
        parsed, ok, err = parse_clinical_json_output(target_json, expected_track="track_b_grounded_biomedical_rag")
        self.assertTrue(ok, err)
        self.assertEqual(parsed.verdict, "SUPPORTED_YES")  # type: ignore[union-attr]
        self.assertEqual(len(parsed.citations), 1)  # type: ignore[union-attr]

        # Title-case Qwen3.5 literals ("Track B", "Insufficient") must normalize cleanly
        qwen_raw = '{"eval_track":"Track B","verdict":"ABSTAIN_CONFLICTING_EVIDENCE","answer_choice":"maybe","clinical_rationale":"Conflicting findings.","citations":[],"evidence_sufficiency":"Insufficient","abstain_flag":true,"confidence":0.3}'
        parsed_q, ok_q, err_q = parse_clinical_json_output(qwen_raw, expected_track="track_b_grounded_biomedical_rag")
        self.assertTrue(ok_q, err_q)
        self.assertEqual(parsed_q.eval_track, "track_b_grounded_biomedical_rag")  # type: ignore[union-attr]
        self.assertEqual(parsed_q.evidence_sufficiency, "INSUFFICIENT")  # type: ignore[union-attr]

        # Malformed JSON must cleanly return ok=False
        _, ok_bad, err_bad = parse_clinical_json_output("not json at all", expected_track="track_a_parametric_clinical_qa")
        self.assertFalse(ok_bad)
        self.assertIsNotNone(err_bad)

    def test_sft_trainer_blocks_fp32_adamw_for_9b_full_ft(self) -> None:
        with self.assertRaises(ValueError):
            train_qwen35_sft(
                run_id="illegal_fp32_adamw_full_ft",
                model_id="Qwen/Qwen3.5-9B",
                curriculum_tier="level3_research",
                method="full_parameter_bf16",
                train_jsonl="dummy_train.jsonl",
                val_jsonl="dummy_val.jsonl",
                split_manifest_path="dummy.json",
                optimizer_name="adamw_torch",
            )

    def test_dpo_preference_builder_step0_parity_and_abstention_calibration(self) -> None:
        rb = [
            {
                "case_id": f"rb_{i}",
                "question": f"Does therapy {i} improve clinical survival in sepsis?",
                "context_docs": [{"doc_id": f"PMID:{100 + i}", "text": f"Randomized trial {i} showed therapy {i} significantly improved 28-day survival in sepsis patients."}],
                "gold_answer_choice": "yes",
                "gold_rationale": f"Randomized trial {i} demonstrated survival improvement in sepsis.",
                "trace_metrics": {"adherence_score": 0.95 if i < 40 else 0.20},
            }
            for i in range(60)
        ]
        with tempfile.TemporaryDirectory() as td:
            pairs, summary = build_audited_dpo_preferences(
                rb,
                max_pairs=80,
                output_pairs_jsonl=Path(td) / "pairs.jsonl",
                output_manual_audit_jsonl=Path(td) / "audit50.jsonl",
                seed=42,
            )
            self.assertEqual(len(pairs), 60)
            self.assertEqual(summary["grounded_pair_count"], 40)
            self.assertEqual(summary["abstention_pair_count"], 20)
            self.assertTrue(summary["initial_audit_gate"]["gate_passed"])
            self.assertEqual(summary["initial_audit_gate"]["sample_size"], 50)
            self.assertTrue((Path(td) / "audit50.jsonl").exists())

        # Step-0 multi-metric logit parity: identical weights MUST PASS, mutated weights MUST FAIL!
        torch.manual_seed(42)
        ref = _TinyCausalLM()
        pol_same = copy.deepcopy(ref)
        inp = torch.randint(0, 32, (2, 8))
        mask = torch.ones_like(inp)
        parity_ok = verify_dpo_step0_logit_parity(pol_same, ref, inp, mask, dtype_label="float32", attention_backend="eager")
        self.assertTrue(parity_ok.preflight_tolerance_passed)
        self.assertAlmostEqual(parity_ok.max_abs_error, 0.0, places=5)

        pol_bad = copy.deepcopy(ref)
        with torch.no_grad():
            pol_bad.proj.weight.add_(0.5)
        parity_fail = verify_dpo_step0_logit_parity(pol_bad, ref, inp, mask, dtype_label="float32", attention_backend="eager")
        self.assertFalse(parity_fail.preflight_tolerance_passed)

        # Validation-only Abstention Gate calibration (20:10:1 cost, <= 5% false abstention)
        val_scored = [
            {
                "reranker_top1_score": 0.85,
                "confidence": 0.90,
                "exact_citation_valid": True,
                "should_abstain": False,
                "answer_correct": True,
                "unsupported_claim": False,
            }
            for _ in range(40)
        ] + [
            {
                "reranker_top1_score": 0.15,
                "confidence": 0.25,
                "exact_citation_valid": True,
                "should_abstain": True,
                "answer_correct": False,
                "unsupported_claim": True,
            }
            for _ in range(15)
        ]
        cal = calibrate_abstention_gate(val_scored, max_false_abstention_rate=0.05)
        self.assertEqual(cal["calibrated_on_split"], "validation_only")
        self.assertLessEqual(cal["val_false_abstention_rate"], 0.05)
        self.assertEqual(cal["val_abstention_recall"], 1.0)
        self.assertEqual(cal["val_safety_cost"], 0.0)


if __name__ == "__main__":
    unittest.main()
