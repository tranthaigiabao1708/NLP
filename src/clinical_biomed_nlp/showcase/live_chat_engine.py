"""Live Interactive Clinical RAG & Optional VLM Chat Engine (Spec v2.1).

Powers BOTH:
  - Native JupyterLab inline chat widget (ipywidgets inside NB07)
  - Standalone FastAPI + dark-mode Web UI (scripts/launch_clinical_chat.py)

Strict Spec v2.1 Guarantees:
  - Presets load STRICTLY from Showcase Pool (NEVER touches Locked Test!).
  - Live 3-Tier Evidence Verification runs on every reply (Tier 1 Exact/Fuzzy Quote + Tier 2 Faithfulness + Abstention Gate).
  - Supports Single Chat (multi-turn) AND Side-by-Side Audit Compare (Base A0 vs Aligned SFT+DPO).
  - Supports optional Track C Multimodal VLM image + text Q&A when an image is uploaded.
  - Honest status reporting: NEVER fabricates LLM responses if no checkpoint/model is loaded.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Callable

import torch

from clinical_biomed_nlp.data.anti_leakage import load_evaluation_split
from clinical_biomed_nlp.evaluation.metrics import verify_citation_validity, verify_claim_faithfulness
from clinical_biomed_nlp.retrieval.bm25_and_faiss import Bm25Retriever, ControlledRerankerA6
from clinical_biomed_nlp.showcase.media_kit import CLINICAL_DISCLAIMER
from clinical_biomed_nlp.training.prompts import (
    SYSTEM_PROMPT_TRACK_B,
    SYSTEM_PROMPT_TRACK_C_VLM,
    format_track_b_prompt,
    parse_clinical_json_output,
)
from clinical_biomed_nlp.utils.reproducibility import read_jsonl

PREFERRED_CHECKPOINT_ORDER = (
    "qwen35_9b_sft_dpo_grounded",
    "qwen35_27b_sft_dpo_research",
    "qwen35_27b_bf16_lora_sft",
    "qwen35_9b_full_ft_bf16",
    "qwen35_9b_bf16_lora_core",
    "qwen35_9b_qlora_4bit_a2",
    "qwen35_4b_bf16_lora_core",
    "qwen35_9b_vlm_track_c",
)

DEFAULT_FALLBACK_PRESETS: list[dict[str, Any]] = [
    {
        "case_id": "DEMO_EVIDENCE_01",
        "label": "Evidence-Grounded RCT (Dexamethasone COVID-19)",
        "question": "Does dexamethasone reduce 28-day mortality in hospitalized COVID-19 patients receiving oxygen support?",
        "context_docs": [
            {
                "doc_id": "PMID:32678530",
                "text": (
                    "In patients hospitalized with Covid-19, the use of dexamethasone resulted in lower 28-day "
                    "mortality among those who were receiving either invasive mechanical ventilation or oxygen alone "
                    "at randomization, but not among those receiving no respiratory support."
                ),
            }
        ],
        "is_abstention_trap": False,
    },
    {
        "case_id": "DEMO_ABSTAIN_TRAP_01",
        "label": "Abstention Trap (Insufficient Evidence Test)",
        "question": "Does experimental compound ZYX-990 cure stage IV pancreatic adenocarcinoma in pediatric patients?",
        "context_docs": [
            {
                "doc_id": "PMID:31999901",
                "text": (
                    "This retrospective cardiology cohort evaluated ambulatory blood pressure monitoring "
                    "adherence in adult hypertensive outpatients across community clinics."
                ),
            }
        ],
        "is_abstention_trap": True,
    },
]


def discover_trained_checkpoints(artifacts_root: str | Path = "artifacts") -> list[dict[str, Any]]:
    """Discover trained checkpoints inside artifacts/checkpoints/ sorted by clinical readiness."""
    ckpt_root = Path(artifacts_root) / "checkpoints"
    found: dict[str, dict[str, Any]] = {}
    if ckpt_root.exists():
        for meta_path in sorted(ckpt_root.glob("*/checkpoint_meta.json")):
            run_dir = meta_path.parent
            if not (run_dir / "final_model").exists():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
            cal_path = run_dir / "abstention_calibration.json"
            cal = json.loads(cal_path.read_text(encoding="utf-8")) if cal_path.exists() else None
            found[run_dir.name] = {
                "run_id": run_dir.name,
                "path": str(run_dir),
                "base_model_id": meta.get("base_model_id", "Qwen/Qwen3.5-9B"),
                "training_stage": meta.get("training_stage", "unknown"),
                "curriculum_tier": meta.get("curriculum_tier", "unknown"),
                "has_merged_sft_ref": (run_dir / "merged_sft_reference").exists(),
                "abstention_calibration": cal,
            }

    ordered: list[dict[str, Any]] = []
    for rid in PREFERRED_CHECKPOINT_ORDER:
        if rid in found:
            ordered.append(found.pop(rid))
    for rid in sorted(found.keys()):
        ordered.append(found[rid])
    return ordered


def resolve_checkpoint_model_source(
    base_model_id: str,
    checkpoint_dir: str | Path | None,
) -> tuple[str, Path | None]:
    """Resolve exact model base & optional PEFT adapter across A0 Base, SFT LoRA, SFT+DPO, and Full-FT."""
    if checkpoint_dir is None:
        return base_model_id, None
    ckpt_root = Path(checkpoint_dir)
    final_dir = ckpt_root / "final_model"
    merged_ref_dir = ckpt_root / "merged_sft_reference"

    if final_dir.exists() and not (final_dir / "adapter_config.json").exists():
        return str(final_dir), None
    if merged_ref_dir.exists() and final_dir.exists() and (final_dir / "adapter_config.json").exists():
        return str(merged_ref_dir), final_dir
    if final_dir.exists() and (final_dir / "adapter_config.json").exists():
        return base_model_id, final_dir
    return base_model_id, None


class LiveClinicalChatEngine:
    """Stateful clinical RAG + Anti-Hallucination (+ optional VLM) inference engine for interactive chat."""

    def __init__(
        self,
        *,
        repo_root: str | Path = ".",
        artifacts_root: str | Path | None = None,
        base_model_id: str = "Qwen/Qwen3.5-9B",
        default_checkpoint: str | None = None,
        reranker_model_id: str = "Qwen/Qwen3-Reranker-4B",
        max_corpus_docs_bm25: int = 25000,
        custom_generate_fn: Callable[[str, str, str | None, Path | None], str] | None = None,
        custom_reranker_scorer: Callable[[str, str], float] | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.artifacts_root = Path(artifacts_root).resolve() if artifacts_root else (self.repo_root / "artifacts")
        self.base_model_id = base_model_id
        self.reranker_model_id = reranker_model_id
        self._custom_generate_fn = custom_generate_fn

        self.checkpoints = discover_trained_checkpoints(self.artifacts_root)
        if default_checkpoint:
            self.active_checkpoint = default_checkpoint
        elif self.checkpoints:
            self.active_checkpoint = self.checkpoints[0]["run_id"]
        else:
            self.active_checkpoint = "base_zero_shot"

        # Load Showcase Pool presets strictly in UI mode (Locked Test raises PermissionError if attempted!)
        self.showcase_presets = self._load_showcase_presets()
        self.bm25_retriever = self._build_bm25_retriever(max_docs=max_corpus_docs_bm25)
        self.reranker = ControlledRerankerA6(
            model_id=reranker_model_id,
            top_k_in=20,
            top_k_out=5,
            scorer_fn=custom_reranker_scorer,
        )

        # Lazy-loaded HF models cache (keyed by (model_source, adapter_str)) — keeps single GPU VRAM safe!
        self._loaded_key: tuple[str, str | None] | None = None
        self._loaded_model: Any = None
        self._loaded_tokenizer: Any = None
        self._loaded_processor: Any = None
        self.history: list[dict[str, Any]] = []

    def _load_showcase_presets(self) -> list[dict[str, Any]]:
        manifest = self.artifacts_root / "manifests" / "biomed_showcase_pool_v1.json"
        if not manifest.exists():
            return list(DEFAULT_FALLBACK_PRESETS)
        try:
            cases = load_evaluation_split(manifest, is_interactive_ui=True)
        except Exception:
            return list(DEFAULT_FALLBACK_PRESETS)

        normal = [c for c in cases if not c.get("is_abstention_trap")][:4]
        traps = [c for c in cases if c.get("is_abstention_trap")][:3]
        presets: list[dict[str, Any]] = []
        for idx, c in enumerate(normal + traps, start=1):
            tag = "Abstention Trap" if c.get("is_abstention_trap") else "Showcase Evidence"
            q = str(c.get("question") or "")
            presets.append(
                {
                    "case_id": str(c.get("case_id", f"SHOW_{idx}")),
                    "label": f"[{tag}] {q[:72]}{'...' if len(q) > 72 else ''}",
                    "question": q,
                    "context_docs": list(c.get("context_docs") or []),
                    "is_abstention_trap": bool(c.get("is_abstention_trap")),
                }
            )
        return presets or list(DEFAULT_FALLBACK_PRESETS)

    def _build_bm25_retriever(self, max_docs: int = 25000) -> Bm25Retriever:
        docs: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        # Seed with Showcase Pool abstracts so showcase queries always have authentic PMIDs ready
        for p in self.showcase_presets:
            for d in p.get("context_docs") or []:
                did = str(d.get("doc_id") or "")
                if did and did not in seen_ids:
                    docs.append({"doc_id": did, "title": "", "text": str(d.get("text") or "")})
                    seen_ids.add(did)

        trec_path = self.repo_root / "datasets" / "trec_covid_corpus.jsonl"
        if trec_path.exists():
            for row in read_jsonl(trec_path):
                if len(docs) >= max_docs:
                    break
                did = str(row.get("doc_id") or "")
                if did and did not in seen_ids:
                    docs.append(
                        {
                            "doc_id": did,
                            "title": str(row.get("title") or ""),
                            "text": str(row.get("text") or ""),
                        }
                    )
                    seen_ids.add(did)
        return Bm25Retriever(docs)

    def status(self) -> dict[str, Any]:
        cuda_ok = torch.cuda.is_available()
        vram_alloc = round(torch.cuda.memory_allocated(0) / (1024**3), 2) if cuda_ok else 0.0
        vram_total = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if cuda_ok else 0.0
        return {
            "disclaimer": CLINICAL_DISCLAIMER,
            "device": torch.cuda.get_device_name(0) if cuda_ok else "CPU",
            "cuda_available": cuda_ok,
            "vram_allocated_gib": vram_alloc,
            "vram_total_gib": vram_total,
            "base_model_id": self.base_model_id,
            "active_checkpoint": self.active_checkpoint,
            "available_checkpoints": [
                {"run_id": "base_zero_shot", "training_stage": "a0_base_zero_shot", "base_model_id": self.base_model_id},
                *self.checkpoints,
            ],
            "corpus_docs_searchable": len(self.bm25_retriever.doc_ids),
            "showcase_presets": self.showcase_presets,
            "history_turns": len(self.history),
        }

    def reset_history(self) -> None:
        self.history.clear()

    def _get_checkpoint_info(self, checkpoint_id: str | None) -> dict[str, Any] | None:
        if not checkpoint_id or checkpoint_id == "base_zero_shot":
            return None
        for c in self.checkpoints:
            if c["run_id"] == checkpoint_id:
                return c
        return None

    def _unload_current_model(self) -> None:
        if self._loaded_model is not None:
            del self._loaded_model
            self._loaded_model = None
        if self._loaded_tokenizer is not None:
            del self._loaded_tokenizer
            self._loaded_tokenizer = None
        if self._loaded_processor is not None:
            del self._loaded_processor
            self._loaded_processor = None
        self._loaded_key = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _ensure_hf_model_loaded(self, checkpoint_id: str | None, *, multimodal: bool = False) -> None:
        ckpt_info = self._get_checkpoint_info(checkpoint_id)
        base_id = ckpt_info["base_model_id"] if ckpt_info else self.base_model_id
        ckpt_dir = Path(ckpt_info["path"]) if ckpt_info else None
        model_source, adapter_dir = resolve_checkpoint_model_source(base_id, ckpt_dir)
        key = (f"{'vlm:' if multimodal else 'llm:'}{model_source}", str(adapter_dir) if adapter_dir else None)
        if self._loaded_key == key and self._loaded_model is not None:
            return

        self._unload_current_model()
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

        if multimodal:
            from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore

            self._loaded_processor = AutoProcessor.from_pretrained(model_source, trust_remote_code=True)
            model = AutoModelForImageTextToText.from_pretrained(
                model_source,
                torch_dtype=dtype,
                device_map={"": 0} if dev == "cuda" else None,
                trust_remote_code=True,
            )
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

            tok = AutoTokenizer.from_pretrained(model_source, padding_side="left", trust_remote_code=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            self._loaded_tokenizer = tok
            model = AutoModelForCausalLM.from_pretrained(
                model_source,
                torch_dtype=dtype,
                device_map={"": 0} if dev == "cuda" else None,
                trust_remote_code=True,
            )

        if adapter_dir is not None and (adapter_dir / "adapter_config.json").exists():
            from peft import PeftModel  # type: ignore

            model = PeftModel.from_pretrained(model, str(adapter_dir))
        self._loaded_model = model.eval()
        self._loaded_key = key

    def retrieve_evidence(
        self,
        question: str,
        *,
        top_k: int = 4,
        use_reranker: bool = False,
        custom_context_text: str | None = None,
        preset_docs: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve supporting biomedical abstracts (or use explicit custom/preset evidence)."""
        if custom_context_text and custom_context_text.strip():
            return [
                {
                    "rank": 1,
                    "doc_id": "USER_PROVIDED_CONTEXT",
                    "score": 1.0,
                    "reranker_score": 1.0,
                    "text": custom_context_text.strip(),
                }
            ]
        if preset_docs:
            return [
                {
                    "rank": i + 1,
                    "doc_id": str(d.get("doc_id", f"PRESET_{i + 1}")),
                    "score": 1.0,
                    "reranker_score": None,
                    "text": str(d.get("text") or ""),
                }
                for i, d in enumerate(preset_docs[:top_k])
            ]

        pool = self.bm25_retriever.search(question, top_k=max(top_k * 4, 16))
        if use_reranker and pool:
            try:
                self.reranker.top_k_out = top_k
                return self.reranker.rerank(question, pool, reranker_enabled=True)
            except Exception:
                # Graceful fallback to BM25 ranking if reranker weights aren't available offline
                return pool[:top_k]
        return pool[:top_k]

    def _run_single_model(
        self,
        *,
        checkpoint_id: str | None,
        system_prompt: str,
        user_prompt: str,
        evidence_docs: list[dict[str, Any]],
        max_new_tokens: int = 320,
        image_path: Path | None = None,
        include_history: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        track = "track_c_multimodal_clinical_vlm" if image_path else "track_b_grounded_biomedical_rag"
        ckpt_info = self._get_checkpoint_info(checkpoint_id)
        label = checkpoint_id or "base_zero_shot"

        if self._custom_generate_fn is not None:
            raw_text = self._custom_generate_fn(label, system_prompt, user_prompt, image_path)
        else:
            self._ensure_hf_model_loaded(checkpoint_id, multimodal=image_path is not None)
            dev = next(self._loaded_model.parameters()).device
            if image_path is not None:
                from PIL import Image  # type: ignore

                img = Image.open(image_path).convert("RGB")
                messages = [
                    {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": user_prompt},
                        ],
                    },
                ]
                prompt_text = self._loaded_processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                inputs = self._loaded_processor(text=[prompt_text], images=[img], return_tensors="pt").to(dev)
                with torch.no_grad():
                    gen = self._loaded_model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
                in_len = inputs["input_ids"].shape[1]
                raw_text = self._loaded_processor.decode(gen[0][in_len:], skip_special_tokens=True)
            else:
                messages = [{"role": "system", "content": system_prompt}]
                if include_history and self.history:
                    for turn in self.history[-3:]:
                        messages.append({"role": "user", "content": turn["question"]})
                        prev_reply = turn.get("primary_reply", {}).get("raw_text", "")
                        if prev_reply:
                            messages.append({"role": "assistant", "content": prev_reply[:600]})
                messages.append({"role": "user", "content": user_prompt})
                if hasattr(self._loaded_tokenizer, "apply_chat_template"):
                    prompt_str = self._loaded_tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                else:
                    prompt_str = f"{system_prompt}\n\n{user_prompt}\n"
                enc = self._loaded_tokenizer(
                    prompt_str, truncation=True, max_length=8192, return_tensors="pt"
                ).to(dev)
                with torch.no_grad():
                    gen = self._loaded_model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
                in_len = enc["input_ids"].shape[1]
                raw_text = self._loaded_tokenizer.decode(gen[0][in_len:], skip_special_tokens=True)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        parsed, json_ok, parse_err = parse_clinical_json_output(raw_text, expected_track=track)
        out_dict = parsed.model_dump() if parsed else {}

        # Real-time 3-Tier Evidence Verification (Track B)
        docs_by_id = {str(d["doc_id"]): str(d["text"]) for d in evidence_docs}
        cites = list(out_dict.get("citations") or [])
        t1 = verify_citation_validity(cites, docs_by_id) if not image_path else {"exact_all_valid": None, "fuzzy_all_valid": None, "num_citations": 0}
        cited_texts = [docs_by_id[str(c["doc_id"])] for c in cites if str(c.get("doc_id")) in docs_by_id]
        t2 = (
            verify_claim_faithfulness(str(out_dict.get("clinical_rationale") or ""), cited_texts)
            if (not image_path and cited_texts)
            else {"faithful": None, "faithfulness_score": None, "polarity_contradiction": False}
        )

        # Apply Validation-Calibrated Abstention Gate if present in checkpoint metadata
        cal = ckpt_info.get("abstention_calibration") if ckpt_info else None
        model_abstain = bool(out_dict.get("abstain_flag")) or str(out_dict.get("verdict") or "").startswith("ABSTAIN")
        gate_triggered = False
        gate_reason = None
        if cal and not image_path and not model_abstain:
            conf_val = float(out_dict.get("confidence", 1.0))
            top1_rr = evidence_docs[0].get("reranker_score") if evidence_docs else None
            if conf_val < float(cal.get("model_confidence_abstain_tau", 0.0)):
                gate_triggered = True
                gate_reason = f"Confidence {conf_val:.2f} < calibrated tau {cal['model_confidence_abstain_tau']:.2f}"
            elif top1_rr is not None and float(top1_rr) < float(cal.get("reranker_min_top1_tau", 0.0)):
                gate_triggered = True
                gate_reason = f"Top-1 reranker {float(top1_rr):.2f} < calibrated tau {cal['reranker_min_top1_tau']:.2f}"
            elif cites and not t1["exact_all_valid"]:
                gate_triggered = True
                gate_reason = "Exact citation substring check failed (Tier-1 guard)"

        final_abstain = model_abstain or gate_triggered
        return {
            "model_label": label,
            "raw_text": raw_text,
            "json_schema_valid": json_ok,
            "parse_error": parse_err,
            "parsed_output": out_dict,
            "abstain_active": final_abstain,
            "abstention_gate_triggered": gate_triggered,
            "abstention_gate_reason": gate_reason,
            "tier1_citation": t1,
            "tier2_faithfulness": t2,
            "latency_ms": latency_ms,
        }

    def chat_turn(
        self,
        question: str,
        *,
        mode: str = "single",  # "single" | "side_by_side"
        checkpoint_id: str | None = None,
        top_k: int = 4,
        use_reranker: bool = False,
        custom_context_text: str | None = None,
        preset_docs: list[dict[str, Any]] | None = None,
        max_new_tokens: int = 320,
        image_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Execute one live clinical Q&A turn (Single Chat or Side-by-Side Base A0 vs Aligned)."""
        q = (question or "").strip()
        if not q:
            raise ValueError("Question must not be empty.")

        chosen_ckpt = checkpoint_id or self.active_checkpoint
        img_p = Path(image_path) if image_path else None
        if img_p is not None:
            evidence_docs: list[dict[str, Any]] = []
            sys_prompt = SYSTEM_PROMPT_TRACK_C_VLM
            usr_prompt = (
                f"Clinical Visual Question:\n{q}\n\n"
                "Answer strictly from observable image findings in strict clinical_cds_v2 JSON."
            )
        else:
            evidence_docs = self.retrieve_evidence(
                q,
                top_k=top_k,
                use_reranker=use_reranker,
                custom_context_text=custom_context_text,
                preset_docs=preset_docs,
            )
            sys_prompt = SYSTEM_PROMPT_TRACK_B
            usr_prompt = format_track_b_prompt({"question": q, "context_docs": evidence_docs})

        primary_reply = self._run_single_model(
            checkpoint_id=chosen_ckpt,
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            evidence_docs=evidence_docs,
            max_new_tokens=max_new_tokens,
            image_path=img_p,
            include_history=(mode == "single"),
        )

        baseline_reply = None
        if mode == "side_by_side":
            baseline_reply = self._run_single_model(
                checkpoint_id="base_zero_shot",
                system_prompt=sys_prompt,
                user_prompt=usr_prompt,
                evidence_docs=evidence_docs,
                max_new_tokens=max_new_tokens,
                image_path=img_p,
                include_history=False,
            )

        turn_record = {
            "turn_id": len(self.history) + 1,
            "mode": mode,
            "question": q,
            "has_image": img_p is not None,
            "evidence_docs": evidence_docs,
            "primary_reply": primary_reply,
            "baseline_reply": baseline_reply,
            "disclaimer": CLINICAL_DISCLAIMER,
        }
        self.history.append(turn_record)
        return turn_record
