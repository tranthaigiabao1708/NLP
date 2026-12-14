"""Authoritative open-license biomedical dataset downloader with strict PubMedQA 3-way separation (NB01)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from clinical_biomed_nlp.utils.reproducibility import sha256_text, utc_now_iso, write_jsonl


def _normalize_medmcqa_row(row: dict[str, Any], idx: int, split_name: str) -> dict[str, Any]:
    cop_map = {0: "A", 1: "B", 2: "C", 3: "D"}
    cop = row.get("cop")
    answer_letter = cop_map.get(cop, "") if isinstance(cop, int) else str(cop or "").strip().upper()
    options = {
        "A": str(row.get("opa") or "").strip(),
        "B": str(row.get("opb") or "").strip(),
        "C": str(row.get("opc") or "").strip(),
        "D": str(row.get("opd") or "").strip(),
    }
    question = str(row.get("question") or "").strip()
    return {
        "case_id": f"MEDMCQA-{split_name.upper()}-{row.get('id', idx)}",
        "eval_track": "track_a_parametric_clinical_qa",
        "source_dataset": "openlifescienceai/medmcqa",
        "source_license": "Apache-2.0",
        "data_tier": "human_exam_curated",
        "origin_split": split_name,
        "medical_specialty": str(row.get("subject_name") or "").strip() or None,
        "topic_name": str(row.get("topic_name") or "").strip() or None,
        "question": question,
        "options": options,
        "context_docs": [],
        "pmids": [],
        "gold_verdict": "SUPPORTED_OPTION" if answer_letter in options else "",
        "gold_answer_choice": answer_letter,
        "gold_rationale": str(row.get("exp") or "").strip() or None,
        "gold_evidence_spans": [],
        "case_sha256": sha256_text(question),
    }


def _normalize_pubmedqa_row(row: dict[str, Any], idx: int, sub_config: str) -> dict[str, Any]:
    tier_map = {
        "pqa_artificial": "synthetic_heuristic",
        "pqa_labeled": "expert_clinician_annotated",
        "pqa_unlabeled": "unlabeled_abstracts",
    }
    ctx_obj = row.get("context") or {}
    contexts = ctx_obj.get("contexts", []) if isinstance(ctx_obj, dict) else (ctx_obj if isinstance(ctx_obj, list) else [])
    pmid = str(row.get("pubid") or f"PUBMEDQA_{sub_config}_{idx}")
    joined_ctx = "\n".join(str(c).strip() for c in contexts if str(c).strip())
    decision = str(row.get("final_decision") or "").strip().lower()
    verdict_map = {
        "yes": "SUPPORTED_YES",
        "no": "SUPPORTED_NO",
        "maybe": "ABSTAIN_INSUFFICIENT_EVIDENCE",
    }
    question = str(row.get("question") or "").strip()
    return {
        "case_id": f"PUBMEDQA-{sub_config.upper()}-{pmid}",
        "eval_track": "track_b_grounded_biomedical_rag",
        "source_dataset": f"qiaojin/PubMedQA:{sub_config}",
        "source_license": "MIT",
        "data_tier": tier_map.get(sub_config, "unknown"),
        "origin_split": sub_config,
        "medical_specialty": None,
        "question": question,
        "options": {"yes": "Yes", "no": "No", "maybe": "Maybe / Insufficient Evidence"},
        "context_docs": [{"doc_id": f"PMID_{pmid}", "text": joined_ctx}] if joined_ctx else [],
        "pmids": [f"PMID_{pmid}"],
        "gold_verdict": verdict_map.get(decision, ""),
        "gold_answer_choice": decision,
        "gold_rationale": str(row.get("long_answer") or "").strip() or None,
        "gold_evidence_spans": [str(contexts[-1]).strip()] if contexts else [],
        "case_sha256": sha256_text(f"{question} || {joined_ctx}"),
    }


def _normalize_medqa_usmle_row(row: dict[str, Any], idx: int, split_name: str) -> dict[str, Any]:
    raw_opts = row.get("options") or {}
    options = {str(k).strip().upper(): str(v).strip() for k, v in raw_opts.items()} if isinstance(raw_opts, dict) else {}
    answer_idx = str(row.get("answer_idx") or "").strip().upper()
    question = str(row.get("question") or "").strip()
    return {
        "case_id": f"USMLE-{split_name.upper()}-{idx:05d}",
        "eval_track": "track_a_parametric_clinical_qa",
        "source_dataset": "GBaker/MedQA-USMLE-4-options",
        "source_license": "CC-BY-4.0",
        "data_tier": "expert_licensing_exam",
        "origin_split": split_name,
        "medical_specialty": None,
        "question": question,
        "options": options,
        "context_docs": [],
        "pmids": [],
        "gold_verdict": "SUPPORTED_OPTION" if answer_idx in options else "",
        "gold_answer_choice": answer_idx,
        "gold_rationale": None,
        "gold_evidence_spans": [],
        "case_sha256": sha256_text(question),
    }


def _normalize_ragbench_row(row: dict[str, Any], idx: int, subset: str, split_name: str) -> dict[str, Any]:
    docs = row.get("documents") or []
    context_docs = [
        {"doc_id": f"RAGBENCH_{subset.upper()}_{idx}_D{d_i}", "text": str(d).strip()}
        for d_i, d in enumerate(docs)
        if str(d).strip()
    ]
    question = str(row.get("question") or "").strip()
    response = str(row.get("response") or "").strip()
    joined_ctx = "\n".join(d["text"] for d in context_docs)
    return {
        "case_id": f"RAGBENCH-{subset.upper()}-{split_name.upper()}-{row.get('id', idx)}",
        "eval_track": "track_b_grounded_biomedical_rag",
        "source_dataset": f"galileo-ai/ragbench:{subset}",
        "source_license": "CC-BY-4.0",
        "data_tier": "rag_evaluation_and_preference_source",
        "origin_split": split_name,
        "medical_specialty": None,
        "question": question,
        "options": {},
        "context_docs": context_docs,
        "pmids": [d["doc_id"] for d in context_docs],
        "gold_verdict": "SUPPORTED_YES" if float(row.get("adherence_score") or 0.0) >= 0.8 else "ABSTAIN_INSUFFICIENT_EVIDENCE",
        "gold_answer_choice": response[:240],
        "gold_rationale": response,
        "trace_metrics": {
            "adherence_score": row.get("adherence_score"),
            "relevance_score": row.get("relevance_score"),
            "completeness_score": row.get("completeness_score"),
            "utilization_score": row.get("utilization_score"),
        },
        "gold_evidence_spans": [],
        "case_sha256": sha256_text(f"{question} || {joined_ctx}"),
    }


def download_all_biomedical_datasets(
    datasets_root: str | Path = "datasets",
    include_trec_covid_corpus: bool = True,
    max_rows_per_source: int | None = None,
) -> dict[str, Any]:
    """Download all 5 open-license biomedical datasets from Hugging Face and save normalized JSONL files.

    Strictly separates PubMedQA into pqa_artificial, pqa_labeled, and pqa_unlabeled (unlabeled NEVER enters SFT).
    """
    from datasets import load_dataset  # type: ignore

    root = Path(datasets_root)
    root.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    summary: dict[str, Any] = {"downloaded_at_utc": utc_now_iso(), "files": {}, "counts": {}}

    def _cap(ds: Any) -> Any:
        if max_rows_per_source is not None and len(ds) > max_rows_per_source:
            return ds.select(range(max_rows_per_source))
        return ds

    # 1. MedMCQA (Apache-2.0)
    medmcqa = load_dataset("openlifescienceai/medmcqa")
    medmcqa_rows: list[dict[str, Any]] = []
    for sp in ("train", "validation"):
        if sp in medmcqa:
            sub = _cap(medmcqa[sp])
            for i, row in enumerate(sub):
                medmcqa_rows.append(_normalize_medmcqa_row(dict(row), i, sp))
    p_medmcqa = write_jsonl(medmcqa_rows, root / "medmcqa_normalized.jsonl")
    summary["files"]["medmcqa"] = str(p_medmcqa)
    summary["counts"]["medmcqa"] = len(medmcqa_rows)

    # 2. PubMedQA (MIT) — STRICT 3-WAY SEPARATION
    for sub_cfg in ("pqa_artificial", "pqa_labeled", "pqa_unlabeled"):
        ds = load_dataset("qiaojin/PubMedQA", sub_cfg)
        rows: list[dict[str, Any]] = []
        for sp in ds.keys():
            sub = _cap(ds[sp])
            for i, row in enumerate(sub):
                rows.append(_normalize_pubmedqa_row(dict(row), i, sub_cfg))
        p_out = write_jsonl(rows, root / f"pubmedqa_{sub_cfg}.jsonl")
        summary["files"][f"pubmedqa_{sub_cfg}"] = str(p_out)
        summary["counts"][f"pubmedqa_{sub_cfg}"] = len(rows)

    # 3. RAGBench Biomedical Subsets (CC-BY-4.0)
    rb_rows: list[dict[str, Any]] = []
    for subset in ("pubmedqa", "covidqa"):
        ds = load_dataset("galileo-ai/ragbench", subset)
        for sp in ds.keys():
            sub = _cap(ds[sp])
            for i, row in enumerate(sub):
                rb_rows.append(_normalize_ragbench_row(dict(row), i, subset, sp))
    p_rb = write_jsonl(rb_rows, root / "ragbench_biomed.jsonl")
    summary["files"]["ragbench_biomed"] = str(p_rb)
    summary["counts"]["ragbench_biomed"] = len(rb_rows)

    # 4. MedQA-USMLE (CC-BY-4.0)
    usmle = load_dataset("GBaker/MedQA-USMLE-4-options")
    usmle_rows: list[dict[str, Any]] = []
    for sp in usmle.keys():
        sub = _cap(usmle[sp])
        for i, row in enumerate(sub):
            usmle_rows.append(_normalize_medqa_usmle_row(dict(row), i, sp))
    p_usmle = write_jsonl(usmle_rows, root / "medqa_usmle.jsonl")
    summary["files"]["medqa_usmle"] = str(p_usmle)
    summary["counts"]["medqa_usmle"] = len(usmle_rows)

    # 5. BEIR / TREC-COVID (CC-BY-SA-4.0) — Corpus + Queries + Qrels kept strictly separate
    if include_trec_covid_corpus:
        corpus_ds = load_dataset("BeIR/trec-covid", "corpus")["corpus"]
        corpus_ds = _cap(corpus_ds)
        corpus_rows = [
            {
                "doc_id": str(r.get("_id") or f"CORD19_{i}"),
                "title": str(r.get("title") or "").strip(),
                "text": str(r.get("text") or "").strip(),
                "source_dataset": "BeIR/trec-covid",
                "source_license": "CC-BY-SA-4.0",
            }
            for i, r in enumerate(corpus_ds)
        ]
        p_corp = write_jsonl(corpus_rows, root / "trec_covid_corpus.jsonl")
        summary["files"]["trec_covid_corpus"] = str(p_corp)
        summary["counts"]["trec_covid_corpus"] = len(corpus_rows)

        queries_ds = load_dataset("BeIR/trec-covid", "queries")["queries"]
        query_rows = [
            {"query_id": str(r.get("_id")), "text": str(r.get("text") or "").strip()}
            for r in queries_ds
        ]
        p_q = write_jsonl(query_rows, root / "trec_covid_queries_eval_only.jsonl")
        summary["files"]["trec_covid_queries_eval_only"] = str(p_q)
        summary["counts"]["trec_covid_queries_eval_only"] = len(query_rows)

    summary["download_elapsed_s"] = round(time.perf_counter() - t0, 2)
    (root / "download_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
