"""CLI backing NB02: BM25 Baseline, Qwen3-Embedding-4B Indexing, and Controlled Ablation A6 Reranker ON/OFF."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_biomed_nlp.evaluation.metrics import compare_ablation_metric, mrr_at_k, ndcg_at_k, recall_at_k
from clinical_biomed_nlp.preflight.model_gate import fetch_hf_model_identity
from clinical_biomed_nlp.retrieval.bm25_and_faiss import (
    BiomedicalVectorIndex,
    Bm25Retriever,
    ControlledRerankerA6,
)
from clinical_biomed_nlp.utils.reproducibility import read_jsonl, set_global_seed, utc_now_iso


def _encode_qwen3_embeddings(
    model_id: str,
    texts: list[str],
    *,
    batch_size: int = 64,
    max_length: int = 512,
) -> np.ndarray:
    from transformers import AutoModel, AutoTokenizer  # type: ignore

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left", trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_id, torch_dtype=dtype, device_map={"": 0} if dev == "cuda" else None, trust_remote_code=True
    ).eval()

    vecs: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(dev)
            out = model(**enc).last_hidden_state
            # Last-token pooling for Qwen3-Embedding
            seq_lens = enc["attention_mask"].sum(dim=1) - 1
            pooled = out[torch.arange(out.size(0), device=dev), seq_lens]
            pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
            vecs.append(pooled.cpu().numpy())
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.vstack(vecs) if vecs else np.zeros((0, 2560), dtype=np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description="NB02 CLI: Build FAISS index and run Retrieval + Ablation A6.")
    parser.add_argument("--corpus-jsonl", default="datasets/trec_covid_corpus.jsonl")
    parser.add_argument("--val-jsonl", default="artifacts/manifests/biomed_val_calib_v1.jsonl")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--reranker-model", default="Qwen/Qwen3-Reranker-4B")
    parser.add_argument("--index-dir", default="artifacts/indices/trec_covid_qwen3_4b")
    parser.add_argument("--report-out", default="artifacts/reports/retrieval_eval_a6.json")
    parser.add_argument("--corpus-limit", type=int, default=None, help="Optional cap for rapid smoke tests.")
    parser.add_argument("--eval-queries-limit", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_global_seed(args.seed)
    t0 = time.perf_counter()
    corpus = read_jsonl(args.corpus_jsonl)
    if args.corpus_limit:
        corpus = corpus[: args.corpus_limit]

    val_rows = [
        r for r in read_jsonl(args.val_jsonl) if r.get("eval_track") == "track_b_grounded_biomedical_rag" and r.get("context_docs")
    ][: args.eval_queries_limit]

    # Ensure val supporting documents exist inside the searchable pool for clean paired evaluation
    existing_ids = {str(d.get("doc_id")) for d in corpus}
    for r in val_rows:
        for d in r.get("context_docs") or []:
            did = str(d.get("doc_id"))
            if did not in existing_ids:
                corpus.append({"doc_id": did, "title": "", "text": str(d.get("text") or "")})
                existing_ids.add(did)

    print(f"=== [NB02] Building BM25 & Qwen3-Embedding Index over {len(corpus)} documents ===")
    bm25 = Bm25Retriever(corpus)

    doc_texts = [f"{d.get('title', '')} {d.get('text', '')}".strip() for d in corpus]
    doc_ids = [str(d.get("doc_id")) for d in corpus]
    t_idx0 = time.perf_counter()
    doc_vecs = _encode_qwen3_embeddings(args.embed_model, doc_texts, batch_size=args.batch_size)
    vec_idx = BiomedicalVectorIndex(doc_ids, doc_texts, doc_vecs, use_gpu=True)
    vec_idx.save(args.index_dir)
    index_elapsed_s = round(time.perf_counter() - t_idx0, 2)

    q_texts = [str(r["question"]) for r in val_rows]
    q_vecs = _encode_qwen3_embeddings(args.embed_model, q_texts, batch_size=args.batch_size)
    dense_candidates = vec_idx.search_vectors(q_vecs, top_k=50)

    rr_ident = fetch_hf_model_identity(args.reranker_model)
    reranker = ControlledRerankerA6(
        model_id=args.reranker_model,
        hf_revision_sha=rr_ident["hf_revision_sha"],
        top_k_in=50,
        top_k_out=16,
    )

    bm25_ndcgs, dense_off_ndcgs, dense_on_ndcgs = [], [], []
    bm25_rec10, dense_off_rec10, dense_on_rec10 = [], [], []
    dense_off_mrr, dense_on_mrr = [], []

    for r, cand_pool in zip(val_rows, dense_candidates):
        qrels = {str(p): 1.0 for p in (r.get("pmids") or [])}
        bm_hits = [h["doc_id"] for h in bm25.search(str(r["question"]), top_k=16)]
        a6_off = [h["doc_id"] for h in reranker.rerank(str(r["question"]), cand_pool, reranker_enabled=False)]
        a6_on = [h["doc_id"] for h in reranker.rerank(str(r["question"]), cand_pool, reranker_enabled=True)]

        bm25_ndcgs.append(ndcg_at_k(bm_hits, qrels, 10))
        dense_off_ndcgs.append(ndcg_at_k(a6_off, qrels, 10))
        dense_on_ndcgs.append(ndcg_at_k(a6_on, qrels, 10))
        bm25_rec10.append(recall_at_k(bm_hits, qrels, 10))
        dense_off_rec10.append(recall_at_k(a6_off, qrels, 10))
        dense_on_rec10.append(recall_at_k(a6_on, qrels, 10))
        dense_off_mrr.append(mrr_at_k(a6_off, qrels, 10))
        dense_on_mrr.append(mrr_at_k(a6_on, qrels, 10))

    # Strict Spec v2.1 statistical comparison (Paired Bootstrap ONLY — NEVER McNemar for NDCG@10!)
    stat_dense_vs_bm25 = compare_ablation_metric("ndcg@10", bm25_ndcgs, dense_off_ndcgs, seed=args.seed)
    stat_a6_reranker = compare_ablation_metric("ndcg@10", dense_off_ndcgs, dense_on_ndcgs, seed=args.seed)

    report = {
        "spec_version": "2.1",
        "evaluated_at_utc": utc_now_iso(),
        "corpus_docs_indexed": len(corpus),
        "val_queries_evaluated": len(val_rows),
        "index_backend": vec_idx.backend,
        "corpus_indexing_s": index_elapsed_s,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "a6_strict_controls": reranker.controls_metadata(),
        "metrics": {
            "bm25": {"ndcg@10": round(float(np.mean(bm25_ndcgs)), 4), "recall@10": round(float(np.mean(bm25_rec10)), 4)},
            "qwen3_embed_a6_reranker_off": {
                "ndcg@10": round(float(np.mean(dense_off_ndcgs)), 4),
                "mrr@10": round(float(np.mean(dense_off_mrr)), 4),
                "recall@10": round(float(np.mean(dense_off_rec10)), 4),
            },
            "qwen3_embed_a6_reranker_on": {
                "ndcg@10": round(float(np.mean(dense_on_ndcgs)), 4),
                "mrr@10": round(float(np.mean(dense_on_mrr)), 4),
                "recall@10": round(float(np.mean(dense_on_rec10)), 4),
            },
        },
        "paired_bootstrap_tests": {
            "qwen3_embed_vs_bm25_ndcg10": stat_dense_vs_bm25,
            "a6_reranker_on_vs_off_ndcg10": stat_a6_reranker,
        },
    }
    out = Path(args.report_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
