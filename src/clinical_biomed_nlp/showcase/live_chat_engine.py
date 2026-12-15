"""Live Interactive Clinical RAG & Optional VLM Chat Engine (Spec v2.1).

Powers ALL THREE user-facing Web Lab chatbot interfaces:
  - Native JupyterLab inline chat widget (OPEN_CHATBOT_HERE.ipynb & NB07 — zero port/proxy needed)
  - Standalone FastAPI Web UI (scripts/launch_clinical_chat.py --port 8010)
  - Interactive Terminal CLI Chatbot (scripts/launch_clinical_chat.py --cli)

Strict Spec v2.1 Guarantees:
  - Presets load STRICTLY from Showcase Pool (NEVER touches Locked Test!).
  - Live 3-Tier Evidence Verification runs on every RAG reply (Tier 1 Exact/Fuzzy Quote + Tier 2 Faithfulness + Abstention Gate).
  - Supports 3 modes: Single Grounded RAG (multi-turn), Side-by-Side Audit (Base A0 vs Trained), and Free Chat (multi-turn).
  - Bilingual Vietnamese & English support: detects Vietnamese queries automatically while preserving exact verbatim quotes.
  - High-VRAM A100 80 GB Optimization: keeps up to 2 models hot in an LRU cache (or uses zero-VRAM PEFT adapter toggle)
    so Side-by-Side turns do not reload 18 GB weights from disk on every message.
  - Honest status reporting: NEVER fabricates LLM responses if no checkpoint/model is loaded.
"""

from __future__ import annotations

import gc
import json
import re
import time
from collections import OrderedDict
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
    render_chat_prompt,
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

SYSTEM_PROMPT_FREE_CHAT = (
    "You are a helpful biomedical & clinical NLP research assistant trained on verified biomedical literature. "
    "Answer clearly, concisely, and accurately in the same language as the user's question (Vietnamese if asked in Vietnamese, "
    "English if asked in English). If clinical evidence is uncertain or requires physician judgment, state that clearly and never fabricate study citations. "
    "Always remind the user when relevant that this is a research prototype, not a certified medical device."
)

VIETNAMESE_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)

DEFAULT_FALLBACK_PRESETS: list[dict[str, Any]] = [
    {
        "case_id": "DEMO_EVIDENCE_01",
        "label": "[Có bằng chứng · EN] Dexamethasone giảm tử vong COVID-19 thở oxy?",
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
        "case_id": "DEMO_CONFLICT_PH24",
        "label": "[Bằng chứng mâu thuẫn · PMID_14992556] Đơn giản hóa đo pH thực quản 24h?",
        "question": "Is simplifying 24-h esophageal pH data analysis by leaving out meals and the 2-h postprandial period feasible?",
        "context_docs": [
            {
                "doc_id": "PMID_14992556",
                "text": (
                    "Artefacts caused by the intake of food may result in falsely positive gastropharyngeal reflux, "
                    "which necessitates a manual review of 24-h pH data. Data obtained by leaving out meals agreed best "
                    "with manually corrected data and detected 79% of patients with gastropharyngeal reflux. "
                    "Many of the falsely positive reflux episodes could be removed, thereby inducing a 9%-18% chance of "
                    "undetected reflux. However, leaving out meals plus a 2-h postprandial period resulted in 21%-50% "
                    "falsely negative tests."
                ),
            }
        ],
        "is_abstention_trap": False,
    },
    {
        "case_id": "DEMO_ABSTAIN_TRAP_01",
        "label": "[Bẫy thiếu căn cứ · Tự từ chối] Hợp chất ZYX-990 chữa ung thư tụy?",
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
    {
        "case_id": "DEMO_VI_GROUNDED_01",
        "label": "[Hỏi bằng Tiếng Việt] Dexamethasone có giảm tử vong COVID-19 thở oxy không?",
        "question": "Dexamethasone có giúp giảm tỷ lệ tử vong 28 ngày ở bệnh nhân COVID-19 nhập viện cần hỗ trợ oxy không?",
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
]


def detect_query_language(text: str) -> str:
    """Detect whether a user question is Vietnamese ('vi') or English ('en')."""
    if VIETNAMESE_DIACRITIC_RE.search(text or ""):
        return "vi"
    return "en"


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
    """Stateful clinical RAG + Anti-Hallucination (+ optional VLM & Free Chat) engine for Web Lab."""

    def __init__(
        self,
        *,
        repo_root: str | Path = ".",
        artifacts_root: str | Path | None = None,
        base_model_id: str = "Qwen/Qwen3.5-9B",
        default_checkpoint: str | None = None,
        reranker_model_id: str = "Qwen/Qwen3-Reranker-4B",
        max_corpus_docs_bm25: int = 25000,
        max_cached_models: int | None = None,
        custom_generate_fn: Callable[[str, str, str | None, Path | None], str] | None = None,
        custom_reranker_scorer: Callable[[str, str], float] | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.artifacts_root = Path(artifacts_root).resolve() if artifacts_root else (self.repo_root / "artifacts")
        self.base_model_id = base_model_id
        self.reranker_model_id = reranker_model_id
        self._custom_generate_fn = custom_generate_fn

        # High-VRAM GPU (e.g., A100 80 GB) safely keeps 2 BF16 9B models (~36 GB total) hot in VRAM for instant Side-by-Side!
        if max_cached_models is not None:
            self.max_cached_models = max(1, int(max_cached_models))
        elif torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / (1024**3)) >= 48.0:
            self.max_cached_models = 2
        else:
            self.max_cached_models = 1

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

        # LRU cache of loaded HF models: key -> {"model": ..., "tokenizer": ..., "processor": ..., "has_peft_adapter": bool, "base_id": str}
        self._model_cache: OrderedDict[tuple[str, str | None], dict[str, Any]] = OrderedDict()
        self.history: list[dict[str, Any]] = []

    def _load_showcase_presets(self) -> list[dict[str, Any]]:
        manifest = self.artifacts_root / "manifests" / "biomed_showcase_pool_v1.json"
        presets: list[dict[str, Any]] = list(DEFAULT_FALLBACK_PRESETS)
        seen_ids = {p["case_id"] for p in presets}
        if not manifest.exists():
            return presets
        try:
            cases = load_evaluation_split(manifest, is_interactive_ui=True)
        except Exception:
            return presets

        normal = [c for c in cases if not c.get("is_abstention_trap")][:3]
        traps = [c for c in cases if c.get("is_abstention_trap")][:2]
        for idx, c in enumerate(normal + traps, start=1):
            cid = str(c.get("case_id", f"SHOW_{idx}"))
            if cid in seen_ids:
                continue
            tag = "Bẫy từ chối · Showcase" if c.get("is_abstention_trap") else "Y văn Showcase"
            q = str(c.get("question") or "")
            presets.append(
                {
                    "case_id": cid,
                    "label": f"[{tag}] {q[:68]}{'...' if len(q) > 68 else ''}",
                    "question": q,
                    "context_docs": list(c.get("context_docs") or []),
                    "is_abstention_trap": bool(c.get("is_abstention_trap")),
                }
            )
            seen_ids.add(cid)
        return presets

    def _build_bm25_retriever(self, max_docs: int = 25000) -> Bm25Retriever:
        docs: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        # Seed with Showcase Pool + default presets so sample queries always have authentic PMIDs ready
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

    def refresh_checkpoints(self) -> list[dict[str, Any]]:
        """Re-scan artifacts/checkpoints/ in case new training finished while server was running."""
        self.checkpoints = discover_trained_checkpoints(self.artifacts_root)
        if self.active_checkpoint == "base_zero_shot" and self.checkpoints:
            self.active_checkpoint = self.checkpoints[0]["run_id"]
        return self.checkpoints

    def status(self) -> dict[str, Any]:
        cuda_ok = torch.cuda.is_available()
        vram_alloc = round(torch.cuda.memory_allocated(0) / (1024**3), 2) if cuda_ok else 0.0
        vram_reserved = round(torch.cuda.memory_reserved(0) / (1024**3), 2) if cuda_ok else 0.0
        vram_total = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if cuda_ok else 0.0
        return {
            "disclaimer": CLINICAL_DISCLAIMER,
            "device": torch.cuda.get_device_name(0) if cuda_ok else "CPU",
            "cuda_available": cuda_ok,
            "vram_allocated_gib": vram_alloc,
            "vram_reserved_gib": vram_reserved,
            "vram_total_gib": vram_total,
            "base_model_id": self.base_model_id,
            "active_checkpoint": self.active_checkpoint,
            "has_trained_checkpoint": len(self.checkpoints) > 0,
            "loaded_models_in_cache": len(self._model_cache),
            "max_cached_models": self.max_cached_models,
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

    def _evict_oldest_model(self) -> None:
        if not self._model_cache:
            return
        _, bundle = self._model_cache.popitem(last=False)
        for k in ("model", "tokenizer", "processor"):
            if bundle.get(k) is not None:
                bundle[k] = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _unload_all_models(self) -> None:
        while self._model_cache:
            self._evict_oldest_model()

    def _get_or_load_hf_bundle(
        self,
        checkpoint_id: str | None,
        *,
        multimodal: bool = False,
    ) -> tuple[dict[str, Any], bool]:
        """Return (bundle, use_disabled_adapter_context).

        Fast paths on A100 80 GB:
          1. Exact LRU cache hit -> 0.0s reload.
          2. Zero-VRAM PEFT adapter toggle: if requesting base_zero_shot and an adapter built directly on
             base_model_id is already loaded in cache, temporarily disable its adapter (0.0s, 0 GB extra!).
          3. Dual-model LRU cache (max_cached_models=2 on >=48 GiB GPU): keeps both Base A0 and SFT+DPO
             hot in VRAM simultaneously (~36 GB / 80 GB).
        """
        ckpt_info = self._get_checkpoint_info(checkpoint_id)
        base_id = ckpt_info["base_model_id"] if ckpt_info else self.base_model_id
        ckpt_dir = Path(ckpt_info["path"]) if ckpt_info else None
        model_source, adapter_dir = resolve_checkpoint_model_source(base_id, ckpt_dir)
        prefix = "vlm:" if multimodal else "llm:"
        key = (f"{prefix}{model_source}", str(adapter_dir) if adapter_dir else None)

        # Fast path 1: exact cache hit
        if key in self._model_cache:
            self._model_cache.move_to_end(key)
            return self._model_cache[key], False

        # Fast path 2: zero-VRAM PEFT disable_adapter() when base_zero_shot shares the exact same base model
        if adapter_dir is None and model_source == base_id:
            for cached_key, bundle in reversed(self._model_cache.items()):
                if (
                    cached_key[0] == f"{prefix}{base_id}"
                    and bundle.get("has_peft_adapter")
                    and hasattr(bundle["model"], "disable_adapter")
                ):
                    self._model_cache.move_to_end(cached_key)
                    return bundle, True

        # Evict oldest entry if cache is full (or if switching into multimodal VLM)
        while len(self._model_cache) >= self.max_cached_models or (multimodal and len(self._model_cache) > 0):
            self._evict_oldest_model()

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

        tokenizer = None
        processor = None
        if multimodal:
            from transformers import AutoModelForImageTextToText, AutoProcessor  # type: ignore

            processor = AutoProcessor.from_pretrained(model_source, trust_remote_code=True)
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
            tokenizer = tok
            model = AutoModelForCausalLM.from_pretrained(
                model_source,
                torch_dtype=dtype,
                device_map={"": 0} if dev == "cuda" else None,
                trust_remote_code=True,
            )

        has_peft = False
        if adapter_dir is not None and (adapter_dir / "adapter_config.json").exists():
            from peft import PeftModel  # type: ignore

            model = PeftModel.from_pretrained(model, str(adapter_dir))
            has_peft = True

        bundle = {
            "model": model.eval(),
            "tokenizer": tokenizer,
            "processor": processor,
            "has_peft_adapter": has_peft,
            "base_id": base_id,
        }
        self._model_cache[key] = bundle
        return bundle, False

    def warmup(self, checkpoint_id: str | None = None) -> dict[str, Any]:
        """Pre-load the active checkpoint onto GPU so the user's first chat message responds quickly."""
        target = checkpoint_id or self.active_checkpoint
        t0 = time.perf_counter()
        if self._custom_generate_fn is None:
            self._get_or_load_hf_bundle(target, multimodal=False)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        st = self.status()
        st["warmed_checkpoint"] = target
        st["warmup_ms"] = elapsed_ms
        return st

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
                return pool[:top_k]
        return pool[:top_k]

    def _build_system_prompt(self, *, mode: str, image_path: Path | None, lang: str) -> str:
        if mode == "free_chat" and image_path is None:
            if lang == "vi":
                return SYSTEM_PROMPT_FREE_CHAT + " Hãy trả lời bằng tiếng Việt rõ ràng, khoa học và dễ hiểu."
            return SYSTEM_PROMPT_FREE_CHAT
        base_prompt = SYSTEM_PROMPT_TRACK_C_VLM if image_path is not None else SYSTEM_PROMPT_TRACK_B
        if lang == "vi":
            return (
                base_prompt
                + " IMPORTANT LANGUAGE RULE: Write `clinical_rationale` in clear, concise Vietnamese, "
                "while keeping every `verbatim_quote` inside `citations` copied EXACTLY character-for-character "
                "in the original language of the retrieved evidence abstract so exact substring verification succeeds."
            )
        return base_prompt

    def _generate_raw(
        self,
        *,
        checkpoint_id: str | None,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int,
        image_path: Path | None,
        include_history: bool,
    ) -> str:
        label = checkpoint_id or "base_zero_shot"
        if self._custom_generate_fn is not None:
            return self._custom_generate_fn(label, system_prompt, user_prompt, image_path)

        bundle, use_disabled_adapter = self._get_or_load_hf_bundle(checkpoint_id, multimodal=image_path is not None)
        model = bundle["model"]
        dev = next(model.parameters()).device

        def _do_generate() -> str:
            if image_path is not None:
                from PIL import Image  # type: ignore

                processor = bundle["processor"]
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
                prompt_text = render_chat_prompt(
                    processor, messages, add_generation_prompt=True, enable_thinking=False
                )
                inputs = processor(text=[prompt_text], images=[img], return_tensors="pt").to(dev)
                with torch.no_grad():
                    gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
                in_len = inputs["input_ids"].shape[1]
                return processor.decode(gen[0][in_len:], skip_special_tokens=True)

            tok = bundle["tokenizer"]
            messages = [{"role": "system", "content": system_prompt}]
            if include_history and self.history:
                for turn in self.history[-4:]:
                    messages.append({"role": "user", "content": turn["question"]})
                    prev_rep = turn.get("primary_reply") or {}
                    prev_parsed = prev_rep.get("parsed_output") or {}
                    prev_reply = str(prev_parsed.get("clinical_rationale") or prev_rep.get("raw_text") or "")
                    if prev_reply:
                        messages.append({"role": "assistant", "content": prev_reply[:600]})
            messages.append({"role": "user", "content": user_prompt})
            prompt_str = render_chat_prompt(
                tok, messages, add_generation_prompt=True, enable_thinking=False
            )
            enc = tok(prompt_str, truncation=True, max_length=8192, return_tensors="pt").to(dev)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
            in_len = enc["input_ids"].shape[1]
            return tok.decode(gen[0][in_len:], skip_special_tokens=True)

        if use_disabled_adapter:
            with model.disable_adapter():
                return _do_generate()
        return _do_generate()

    def _run_single_model(
        self,
        *,
        checkpoint_id: str | None,
        system_prompt: str,
        user_prompt: str,
        evidence_docs: list[dict[str, Any]],
        max_new_tokens: int = 512,
        image_path: Path | None = None,
        include_history: bool = True,
        free_chat: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        track = "track_c_multimodal_clinical_vlm" if image_path else "track_b_grounded_biomedical_rag"
        ckpt_info = self._get_checkpoint_info(checkpoint_id)
        label = checkpoint_id or "base_zero_shot"

        raw_text = self._generate_raw(
            checkpoint_id=checkpoint_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_new_tokens=max_new_tokens,
            image_path=image_path,
            include_history=include_history,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        if free_chat and image_path is None:
            return {
                "model_label": label,
                "raw_text": raw_text,
                "json_schema_valid": True,
                "parse_error": None,
                "parsed_output": {
                    "verdict": "FREE_CHAT",
                    "clinical_rationale": raw_text.strip(),
                    "citations": [],
                },
                "abstain_active": False,
                "abstention_gate_triggered": False,
                "abstention_gate_reason": None,
                "tier1_citation": {"exact_all_valid": None, "fuzzy_all_valid": None, "num_citations": 0},
                "tier2_faithfulness": {"faithful": None, "faithfulness_score": None, "polarity_contradiction": False},
                "latency_ms": latency_ms,
            }

        parsed, json_ok, parse_err = parse_clinical_json_output(raw_text, expected_track=track)
        out_dict = parsed.model_dump() if parsed else {}

        # Real-time 3-Tier Evidence Verification (Track B)
        docs_by_id = {str(d["doc_id"]): str(d["text"]) for d in evidence_docs}
        cites = list(out_dict.get("citations") or [])
        t1 = (
            verify_citation_validity(cites, docs_by_id)
            if not image_path
            else {"exact_all_valid": None, "fuzzy_all_valid": None, "num_citations": 0}
        )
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
        mode: str = "single",  # "single" | "side_by_side" | "free_chat"
        checkpoint_id: str | None = None,
        top_k: int = 4,
        use_reranker: bool = False,
        custom_context_text: str | None = None,
        preset_docs: list[dict[str, Any]] | None = None,
        max_new_tokens: int = 512,
        image_path: str | Path | None = None,
        response_language: str = "auto",  # "auto" | "vi" | "en"
    ) -> dict[str, Any]:
        """Execute one live clinical Q&A turn (Single Grounded RAG, Side-by-Side, or Free Chat)."""
        q = (question or "").strip()
        if not q:
            raise ValueError("Question must not be empty.")
        if mode not in ("single", "side_by_side", "free_chat"):
            raise ValueError(f"Unsupported chat mode: {mode}")

        chosen_ckpt = checkpoint_id or self.active_checkpoint
        img_p = Path(image_path) if image_path else None
        lang = detect_query_language(q) if response_language == "auto" else response_language
        sys_prompt = self._build_system_prompt(mode=mode, image_path=img_p, lang=lang)

        if img_p is not None:
            evidence_docs: list[dict[str, Any]] = []
            usr_prompt = (
                f"Clinical Visual Question:\n{q}\n\n"
                "Answer strictly from observable image findings in strict clinical_cds_v2 JSON."
            )
        elif mode == "free_chat":
            evidence_docs = []
            usr_prompt = q
            if custom_context_text and custom_context_text.strip():
                evidence_docs = self.retrieve_evidence(q, custom_context_text=custom_context_text)
                usr_prompt = f"Reference context:\n{custom_context_text.strip()}\n\nUser question:\n{q}"
        else:
            evidence_docs = self.retrieve_evidence(
                q,
                top_k=top_k,
                use_reranker=use_reranker,
                custom_context_text=custom_context_text,
                preset_docs=preset_docs,
            )
            usr_prompt = format_track_b_prompt({"question": q, "context_docs": evidence_docs})

        primary_reply = self._run_single_model(
            checkpoint_id=chosen_ckpt,
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            evidence_docs=evidence_docs,
            max_new_tokens=max_new_tokens,
            image_path=img_p,
            include_history=(mode in ("single", "free_chat")),
            free_chat=(mode == "free_chat"),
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
                free_chat=False,
            )

        turn_record = {
            "turn_id": len(self.history) + 1,
            "mode": mode,
            "response_language": lang,
            "question": q,
            "has_image": img_p is not None,
            "evidence_docs": evidence_docs,
            "primary_reply": primary_reply,
            "baseline_reply": baseline_reply,
            "disclaimer": CLINICAL_DISCLAIMER,
        }
        self.history.append(turn_record)
        return turn_record
