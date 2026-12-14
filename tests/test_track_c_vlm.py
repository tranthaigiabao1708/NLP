"""Tests for Optional Track C: Multimodal Clinical VLM (NB08, image dHash anti-leakage & visual traps)."""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clinical_biomed_nlp.data.anti_leakage import load_evaluation_split
from clinical_biomed_nlp.data.vlm_data import (
    build_visual_abstention_traps,
    build_vlm_anti_leakage_splits,
    compute_image_fingerprints,
    hamming_distance_64bit,
    purge_leaked_vlm_images,
)
from clinical_biomed_nlp.preflight.model_gate import inspect_vlm_module_tree
from clinical_biomed_nlp.utils.config import load_yaml


class _MiniVlmModel(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.vision_tower = nn.Module()
        self.vision_tower.patch_proj = nn.Linear(d, d)
        self.merger = nn.Linear(d, d)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d, d)
        self.lm_head = nn.Linear(d, 32)


class TestOptionalTrackCVlm(unittest.TestCase):
    def test_vlm_config_is_toggleable_and_nb08_valid(self) -> None:
        vlm_cfg = load_yaml(ROOT / "configs/experiments/e4_multimodal_clinical_vlm.yaml")
        self.assertFalse(vlm_cfg["enabled_by_default"])
        self.assertEqual(vlm_cfg["eval_track"], "track_c_multimodal_clinical_vlm")
        self.assertEqual(vlm_cfg["model"]["base_model_id"], "Qwen/Qwen3.5-9B")
        self.assertFalse(vlm_cfg["model"]["freeze_vision_tower"])

        nb_path = ROOT / "notebooks/NB08_multimodal_clinical_vlm.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
            ast.parse("".join(cell["source"]), filename=f"NB08#cell{idx}")

    def test_vlm_preflight_discovers_vision_and_language_lora_targets(self) -> None:
        model = _MiniVlmModel()
        vlm_tree = inspect_vlm_module_tree(
            model, config_dict={"vision_config": {"patch_size": 14, "hidden_size": 1152, "depth": 27}}
        )
        self.assertTrue(vlm_tree["vlm_ready"])
        self.assertEqual(vlm_tree["vision_config_summary"]["patch_size"], 14)
        self.assertIn("patch_proj", vlm_tree["vlm_vision_lora_leaf_names"])
        self.assertIn("merger", vlm_tree["vlm_vision_lora_leaf_names"])
        self.assertIn("q_proj", vlm_tree["vlm_multimodal_lora_targets"])
        self.assertIn("patch_proj", vlm_tree["vlm_multimodal_lora_targets"])
        self.assertEqual(vlm_tree["vlm_exclude_modules"], ["lm_head"])

    def test_image_dhash_dedup_and_vlm_splits_and_locked_guard(self) -> None:
        rng = np.random.default_rng(42)
        # Base synthetic radiograph with smooth spatial gradient (distinct dHash structure)
        yy, xx = np.mgrid[0:64, 0:64]
        img_a = ((xx * 3.0 + yy * 1.5) % 255).astype(np.uint8)
        # Slightly brightness-perturbed copy -> different SHA-256, identical/near-identical dHash!
        img_a_perturbed = np.clip(img_a.astype(np.int32) + 3, 0, 255).astype(np.uint8)
        # Distinct structural pattern -> far dHash
        img_b = (((xx - 32) ** 2 + (yy - 32) ** 2) % 255).astype(np.uint8)

        sha_a, dh_a = compute_image_fingerprints(img_a)
        sha_ap, dh_ap = compute_image_fingerprints(img_a_perturbed)
        sha_b, dh_b = compute_image_fingerprints(img_b)

        self.assertNotEqual(sha_a, sha_ap)
        self.assertLessEqual(hamming_distance_64bit(dh_a, dh_ap), 4)
        self.assertGreater(hamming_distance_64bit(dh_a, dh_b), 4)

        prot = [{"case_id": "P1", "image_sha256": sha_a, "image_dhash_64": dh_a}]
        cands = [
            {"case_id": "C_EXACT", "image_sha256": sha_a, "image_dhash_64": dh_a},
            {"case_id": "C_DHASH", "image_sha256": sha_ap, "image_dhash_64": dh_ap},
            {"case_id": "C_CLEAN", "image_sha256": sha_b, "image_dhash_64": dh_b},
        ]
        clean, rem = purge_leaked_vlm_images(prot, cands, dhash_hamming_threshold=4)
        self.assertEqual([r["case_id"] for r in clean], ["C_CLEAN"])
        self.assertEqual(rem["exact_image_sha256"], 1)
        self.assertEqual(rem["perceptual_dhash_near_dup"], 1)

        # Build 30 distinct synthetic medical images across PathVQA & VQA-RAD
        vlm_rows = []
        for i in range(30):
            arr = rng.integers(0, 255, size=(32, 32), dtype=np.uint8)
            sha_i, dh_i = compute_image_fingerprints(arr)
            vlm_rows.append(
                {
                    "case_id": f"VLM-{i}",
                    "eval_track": "track_c_multimodal_clinical_vlm",
                    "source_dataset": "flaviagiammarino/path-vqa" if i < 20 else "flaviagiammarino/vqa-rad",
                    "source_license": "MIT" if i < 20 else "CC0-1.0",
                    "question_type": "closed_ended" if i % 2 == 0 else "open_ended",
                    "image_path": f"images/img_{i}.png",
                    "image_sha256": sha_i,
                    "image_dhash_64": dh_i,
                    "question": f"Is abnormality {i} visible on this slide?",
                    "gold_answer": "yes" if i % 2 == 0 else "adenocarcinoma",
                    "gold_verdict": "SUPPORTED_VISUAL_FINDING",
                    "is_visual_abstention_trap": False,
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            manifest = build_vlm_anti_leakage_splits(
                vlm_rows, manifests_dir=tmp, mismatched_traps=2, non_visual_traps=2, seed=42
            )
            self.assertTrue(all(manifest.leakage_invariants.values()))
            self.assertGreater(manifest.partition_counts["vlm_locked_test_visual_abstention_traps"], 0)

            # Guard works identically on Track C VLM Locked Test vs Showcase Pool!
            show = load_evaluation_split(manifest.vlm_showcase_pool_path, is_interactive_ui=True)
            self.assertGreater(len(show), 0)
            with self.assertRaises(PermissionError):
                load_evaluation_split(manifest.vlm_locked_test_path, is_interactive_ui=True)
            lock = load_evaluation_split(
                manifest.vlm_locked_test_path, is_interactive_ui=False, allow_locked_test=True
            )
            self.assertEqual(len(lock), manifest.partition_counts["vlm_locked_test_total"])


if __name__ == "__main__":
    unittest.main()
