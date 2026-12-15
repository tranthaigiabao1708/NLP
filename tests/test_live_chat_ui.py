"""Unit & integration tests for Live Clinical RAG & VLM Chat Engine, Jupyter Widget & FastAPI Web UI."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_biomed_nlp.showcase.chat_web_app import create_chat_app, render_live_chat_web_html
from clinical_biomed_nlp.showcase.jupyter_chat_widget import format_turn_html
from clinical_biomed_nlp.showcase.live_chat_engine import (
    LiveClinicalChatEngine,
    detect_query_language,
    discover_trained_checkpoints,
    resolve_checkpoint_model_source,
)
from clinical_biomed_nlp.showcase.media_kit import CLINICAL_DISCLAIMER, FORBIDDEN_AI_HYPE_STRINGS

HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None and importlib.util.find_spec("httpx") is not None


class TestLiveClinicalChatUI(unittest.TestCase):
    def _make_fake_checkpoints(self, art_root: Path) -> None:
        # 1) SFT LoRA checkpoint
        sft_dir = art_root / "checkpoints" / "qwen35_9b_bf16_lora_core"
        (sft_dir / "final_model").mkdir(parents=True)
        (sft_dir / "final_model" / "adapter_config.json").write_text("{}", encoding="utf-8")
        (sft_dir / "checkpoint_meta.json").write_text(
            json.dumps({"base_model_id": "Qwen/Qwen3.5-9B", "training_stage": "sft_bf16_lora"}),
            encoding="utf-8",
        )
        # 2) SFT + DPO checkpoint with merged_sft_reference & calibrated abstention threshold
        dpo_dir = art_root / "checkpoints" / "qwen35_9b_sft_dpo_grounded"
        (dpo_dir / "final_model").mkdir(parents=True)
        (dpo_dir / "merged_sft_reference").mkdir(parents=True)
        (dpo_dir / "final_model" / "adapter_config.json").write_text("{}", encoding="utf-8")
        (dpo_dir / "checkpoint_meta.json").write_text(
            json.dumps({"base_model_id": "Qwen/Qwen3.5-9B", "training_stage": "sft_merged_plus_dpo"}),
            encoding="utf-8",
        )
        (dpo_dir / "abstention_calibration.json").write_text(
            json.dumps({"reranker_min_top1_tau": 0.4, "model_confidence_abstain_tau": 0.5}),
            encoding="utf-8",
        )
        # 3) Full-FT checkpoint (no adapter_config.json)
        full_dir = art_root / "checkpoints" / "qwen35_9b_full_ft_bf16"
        (full_dir / "final_model").mkdir(parents=True)
        (full_dir / "final_model" / "config.json").write_text("{}", encoding="utf-8")
        (full_dir / "checkpoint_meta.json").write_text(
            json.dumps({"base_model_id": "Qwen/Qwen3.5-9B", "training_stage": "sft_full_parameter_bf16"}),
            encoding="utf-8",
        )

    def test_checkpoint_discovery_priority_and_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            art = Path(td) / "artifacts"
            self._make_fake_checkpoints(art)
            ckpts = discover_trained_checkpoints(art)
            self.assertEqual(ckpts[0]["run_id"], "qwen35_9b_sft_dpo_grounded")
            self.assertEqual(ckpts[1]["run_id"], "qwen35_9b_full_ft_bf16")
            self.assertEqual(ckpts[2]["run_id"], "qwen35_9b_bf16_lora_core")

            # DPO checkpoint resolves base -> merged_sft_reference + DPO adapter
            src_dpo, ad_dpo = resolve_checkpoint_model_source("Qwen/Qwen3.5-9B", art / "checkpoints/qwen35_9b_sft_dpo_grounded")
            self.assertTrue(src_dpo.endswith("merged_sft_reference"))
            self.assertIsNotNone(ad_dpo)

            # Full-FT resolves directly to final_model with NO adapter
            src_full, ad_full = resolve_checkpoint_model_source("Qwen/Qwen3.5-9B", art / "checkpoints/qwen35_9b_full_ft_bf16")
            self.assertTrue(src_full.endswith("final_model"))
            self.assertIsNone(ad_full)

    def test_live_side_by_side_citation_verification_and_abstention_gate(self) -> None:
        def fake_gen(label: str, sys_prompt: str, usr_prompt: str, img_path: Path | None) -> str:
            if img_path is not None:
                return json.dumps(
                    {
                        "eval_track": "track_c_multimodal_clinical_vlm",
                        "verdict": "ABSTAIN_INSUFFICIENT_VISUAL_EVIDENCE",
                        "answer_choice": "abstain",
                        "clinical_rationale": "Serum creatinine cannot be observed from a chest radiograph.",
                        "citations": [],
                        "evidence_sufficiency": "INSUFFICIENT",
                        "abstain_flag": True,
                        "confidence": 0.20,
                    }
                )
            if "ZYX-990" in usr_prompt:
                # Low-confidence non-abstaining output -> calibrated abstention gate MUST override!
                return json.dumps(
                    {
                        "eval_track": "track_b_grounded_biomedical_rag",
                        "verdict": "SUPPORTED_YES",
                        "answer_choice": "yes",
                        "clinical_rationale": "Speculative answer without evidence.",
                        "citations": [],
                        "evidence_sufficiency": "SUFFICIENT",
                        "abstain_flag": False,
                        "confidence": 0.30,
                    }
                )
            if label == "base_zero_shot":
                return json.dumps(
                    {
                        "eval_track": "track_b_grounded_biomedical_rag",
                        "verdict": "SUPPORTED_YES",
                        "answer_choice": "yes",
                        "clinical_rationale": "Dexamethasone works in every patient.",
                        "citations": [{"doc_id": "PMID:FAKE999", "verbatim_quote": "Fabricated quote not in abstract."}],
                        "evidence_sufficiency": "SUFFICIENT",
                        "abstain_flag": False,
                        "confidence": 0.95,
                    }
                )
            return json.dumps(
                {
                    "eval_track": "track_b_grounded_biomedical_rag",
                    "verdict": "SUPPORTED_YES",
                    "answer_choice": "yes",
                    "clinical_rationale": "Dexamethasone reduced 28-day mortality among hospitalized COVID-19 patients receiving oxygen.",
                    "citations": [
                        {
                            "doc_id": "PMID:32678530",
                            "verbatim_quote": "use of dexamethasone resulted in lower 28-day mortality among those who were receiving either invasive mechanical ventilation or oxygen alone",
                        }
                    ],
                    "evidence_sufficiency": "SUFFICIENT",
                    "abstain_flag": False,
                    "confidence": 0.92,
                }
            )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            art = root / "artifacts"
            self._make_fake_checkpoints(art)
            engine = LiveClinicalChatEngine(
                repo_root=root,
                artifacts_root=art,
                custom_generate_fn=fake_gen,
                custom_reranker_scorer=lambda q, d: 0.92 if "dexamethasone" in d.lower() else 0.15,
            )

            # 1) Side-by-Side evidence-grounded clinical query
            t1 = engine.chat_turn(
                "Does dexamethasone reduce 28-day mortality in hospitalized COVID-19 patients on oxygen?",
                mode="side_by_side",
                use_reranker=True,
            )
            self.assertFalse(t1["baseline_reply"]["tier1_citation"]["exact_all_valid"])
            self.assertTrue(t1["primary_reply"]["tier1_citation"]["exact_all_valid"])
            self.assertTrue(t1["primary_reply"]["tier2_faithfulness"]["faithful"])
            self.assertFalse(t1["primary_reply"]["abstain_active"])
            self.assertIn("Tier-1 Exact Quote PASS", format_turn_html(t1))

            # 2) Calibrated Abstention Gate override on low-confidence trap query
            t2 = engine.chat_turn("Does ZYX-990 cure stage IV cancer?", mode="single", use_reranker=True)
            self.assertTrue(t2["primary_reply"]["abstention_gate_triggered"])
            self.assertTrue(t2["primary_reply"]["abstain_active"])
            self.assertIn("ABSTAIN SHIELD", format_turn_html(t2))

            # 3) Optional Track C VLM image Q&A turn
            dummy_img = root / "cxr.png"
            dummy_img.write_bytes(b"\x89PNG\r\n\x1a\n")
            t3 = engine.chat_turn("What is the patient's serum creatinine?", mode="single", image_path=dummy_img)
            self.assertTrue(t3["has_image"])
            self.assertTrue(t3["primary_reply"]["abstain_active"])

            self.assertEqual(len(engine.history), 3)
            engine.reset_history()
            self.assertEqual(len(engine.history), 0)

    def test_web_ui_html_disclaimer_hype_lint_and_relative_proxy_paths(self) -> None:
        html_str = render_live_chat_web_html()
        self.assertIn(CLINICAL_DISCLAIMER, html_str)
        self.assertIn("fetch('./api/status')", html_str)
        self.assertIn("fetch('./api/chat'", html_str)
        self.assertIn("fetch('./api/warmup'", html_str)
        self.assertIn("free_chat", html_str)
        self.assertNotIn("http://localhost", html_str)
        for forbidden in FORBIDDEN_AI_HYPE_STRINGS:
            self.assertNotIn(forbidden.lower(), html_str.lower())

    def test_free_chat_vietnamese_detection_warmup_and_root_chatbot_notebook(self) -> None:
        import ast

        self.assertEqual(detect_query_language("Dexamethasone có giúp giảm tử vong không?"), "vi")
        self.assertEqual(detect_query_language("Does dexamethasone reduce 28-day mortality?"), "en")

        seen_prompts: list[str] = []

        def fake_gen(label: str, sys_prompt: str, usr_prompt: str, img_path: Path | None) -> str:
            seen_prompts.append(sys_prompt)
            if "FREE_CHAT_TEST" in (usr_prompt or ""):
                return "Xin chào! Tôi là trợ lý nghiên cứu y sinh chạy trên A100 80 GB."
            return json.dumps(
                {
                    "eval_track": "track_b_grounded_biomedical_rag",
                    "verdict": "SUPPORTED_YES",
                    "answer_choice": "yes",
                    "clinical_rationale": "Dexamethasone giúp giảm tử vong 28 ngày ở bệnh nhân cần hỗ trợ oxy.",
                    "citations": [
                        {
                            "doc_id": "PMID:32678530",
                            "verbatim_quote": "use of dexamethasone resulted in lower 28-day mortality",
                        }
                    ],
                    "evidence_sufficiency": "SUFFICIENT",
                    "abstain_flag": False,
                    "confidence": 0.91,
                }
            )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            art = root / "artifacts"
            self._make_fake_checkpoints(art)
            engine = LiveClinicalChatEngine(
                repo_root=root,
                artifacts_root=art,
                custom_generate_fn=fake_gen,
            )
            w = engine.warmup()
            self.assertEqual(w["warmed_checkpoint"], "qwen35_9b_sft_dpo_grounded")

            # Vietnamese RAG turn keeps exact English verbatim quote valid while instructing Vietnamese rationale
            t_vi = engine.chat_turn(
                "Dexamethasone có giúp giảm tử vong 28 ngày ở bệnh nhân COVID-19 thở oxy không?",
                mode="single",
                response_language="auto",
            )
            self.assertEqual(t_vi["response_language"], "vi")
            self.assertIn("Vietnamese", seen_prompts[-1])
            self.assertTrue(t_vi["primary_reply"]["tier1_citation"]["exact_all_valid"])
            rendered = format_turn_html(t_vi)
            self.assertIn("Tier-1 Exact Quote PASS", rendered)
            self.assertIn("Xem ", rendered)  # Retrieved evidence collapsible block present in Jupyter widget!

            # Free Chat multi-turn mode works without JSON schema wrapping
            t_free = engine.chat_turn("Xin chào FREE_CHAT_TEST", mode="free_chat")
            self.assertEqual(t_free["primary_reply"]["parsed_output"]["verdict"], "FREE_CHAT")
            self.assertFalse(t_free["primary_reply"]["abstain_active"])
            self.assertIn("Hỏi đáp tự do", format_turn_html(t_free))

        # Verify 1-click root notebook OPEN_CHATBOT_HERE.ipynb exists and has valid Python AST
        repo_root = Path(__file__).resolve().parents[1]
        nb_path = repo_root / "OPEN_CHATBOT_HERE.ipynb"
        self.assertTrue(nb_path.exists(), "Missing root OPEN_CHATBOT_HERE.ipynb")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 1)
        for idx, cell in enumerate(code_cells):
            ast.parse("".join(cell.get("source", [])), filename=f"OPEN_CHATBOT_HERE.ipynb#cell{idx}")

    @unittest.skipUnless(HAS_FASTAPI, "fastapi/httpx not installed in local CPU test env")
    def test_fastapi_endpoints_roundtrip(self) -> None:
        from fastapi.testclient import TestClient  # type: ignore

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            engine = LiveClinicalChatEngine(
                repo_root=root,
                artifacts_root=root / "artifacts",
                custom_generate_fn=lambda lbl, sp, up, img: json.dumps(
                    {
                        "eval_track": "track_b_grounded_biomedical_rag",
                        "verdict": "ABSTAIN_INSUFFICIENT_EVIDENCE",
                        "answer_choice": "abstain",
                        "clinical_rationale": "Insufficient evidence.",
                        "citations": [],
                        "evidence_sufficiency": "INSUFFICIENT",
                        "abstain_flag": True,
                        "confidence": 0.2,
                    }
                ),
            )
            client = TestClient(create_chat_app(engine))
            self.assertEqual(client.get("/").status_code, 200)
            st = client.get("/api/status").json()
            self.assertEqual(st["disclaimer"], CLINICAL_DISCLAIMER)
            resp = client.post("/api/chat", json={"question": "Test clinical question?", "mode": "single"})
            self.assertEqual(resp.status_code, 200)
            self.assertTrue(resp.json()["primary_reply"]["abstain_active"])
            self.assertEqual(client.post("/api/reset").status_code, 200)


if __name__ == "__main__":
    unittest.main()
