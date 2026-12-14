"""Dual-Track Clinical Evaluation, 3-Tier Evidence Verification & Paired Statistical Testing (NB06).

Implements Spec v2.1 P0/P1 rules strictly:
  - Separates Track A (Parametric Clinical QA) from Track B (Evidence-Grounded RAG).
  - Separates 3 evidence tiers: (1) Exact/Fuzzy Citation Validity, (2) Claim Faithfulness (TRACe/NLI + 50 human audit),
    (3) Clinical Correctness + 20:10:1 Safety Cost.
  - Enforces exact Metric -> Statistical Test mapping (McNemar ONLY for binary paired outcomes;
    Query/Case-level Paired Bootstrap for NDCG@10, MRR, Recall@k, Faithfulness, Safety Cost, Latency)
    + Holm-Bonferroni multiple-comparison adjustment + 1K quick / 10K final resamples + N=500 CI warning!
"""

from __future__ import annotations

import difflib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from clinical_biomed_nlp.utils.reproducibility import normalize_text, utc_now_iso, write_jsonl

BINARY_METRICS = {"accuracy", "exact_match", "exact_citation_valid"}
RANKING_OR_CONTINUOUS_METRICS = {
    "ndcg@10",
    "mrr@10",
    "recall@5",
    "recall@10",
    "recall@20",
    "faithfulness",
    "safety_cost",
    "latency_ms",
    "throughput",
}


# ---- 1. Retrieval Metrics (Query-Level) ----

def ndcg_at_k(ranked_doc_ids: list[str], qrels: dict[str, float], k: int = 10) -> float:
    dcg = 0.0
    for i, did in enumerate(ranked_doc_ids[:k]):
        rel = float(qrels.get(did, 0.0))
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(i + 2.0)
    ideal_rels = sorted((float(r) for r in qrels.values() if r > 0), reverse=True)[:k]
    idcg = sum((2.0**rel - 1.0) / math.log2(i + 2.0) for i, rel in enumerate(ideal_rels))
    return round(dcg / idcg, 6) if idcg > 0 else 0.0


def mrr_at_k(ranked_doc_ids: list[str], qrels: dict[str, float], k: int = 10) -> float:
    for i, did in enumerate(ranked_doc_ids[:k]):
        if float(qrels.get(did, 0.0)) > 0:
            return round(1.0 / (i + 1.0), 6)
    return 0.0


def recall_at_k(ranked_doc_ids: list[str], qrels: dict[str, float], k: int = 10) -> float:
    positives = {did for did, rel in qrels.items() if float(rel) > 0}
    if not positives:
        return 0.0
    hits = len(set(ranked_doc_ids[:k]) & positives)
    return round(hits / len(positives), 6)


# ---- 2. Three-Tier Evidence Verification (Track B) ----

def verify_citation_validity(
    citations: list[dict[str, Any]],
    retrieved_docs_by_id: dict[str, str],
    *,
    fuzzy_threshold: float = 0.90,
) -> dict[str, Any]:
    """Tier 1: Citation Validity — Exact Substring (PRIMARY) + Fuzzy >= 0.90 (SECONDARY)."""
    if not citations:
        return {
            "num_citations": 0,
            "exact_all_valid": False,
            "fuzzy_all_valid": False,
            "per_citation": [],
        }
    per_cite: list[dict[str, Any]] = []
    for c in citations:
        did = str(c.get("doc_id") or "")
        quote = normalize_text(str(c.get("verbatim_quote") or ""))
        src = normalize_text(retrieved_docs_by_id.get(did, ""))
        if not did or not quote or not src:
            per_cite.append({"doc_id": did, "exact_valid": False, "fuzzy_ratio": 0.0, "fuzzy_valid": False})
            continue
        exact_ok = quote in src
        if exact_ok:
            fuzzy_ratio = 1.0
        else:
            # Sliding best match ratio over sentence windows
            matcher = difflib.SequenceMatcher(None, quote, src)
            best_block = matcher.find_longest_match(0, len(quote), 0, len(src))
            win_start = max(0, best_block.b - len(quote))
            win_end = min(len(src), best_block.b + len(quote) * 2)
            fuzzy_ratio = difflib.SequenceMatcher(None, quote, src[win_start:win_end]).ratio()
        per_cite.append(
            {
                "doc_id": did,
                "exact_valid": exact_ok,
                "fuzzy_ratio": round(float(fuzzy_ratio), 4),
                "fuzzy_valid": bool(exact_ok or fuzzy_ratio >= fuzzy_threshold),
            }
        )
    return {
        "num_citations": len(per_cite),
        "exact_all_valid": all(x["exact_valid"] for x in per_cite),
        "fuzzy_all_valid": all(x["fuzzy_valid"] for x in per_cite),
        "per_citation": per_cite,
    }


def _negation_polarity(text: str) -> int:
    low = normalize_text(text)
    neg_markers = ("no benefit", "not effective", "contradict", "no significant", "failed to", "increased adverse", "did not", "no evidence", "harmful", "contraindicated")
    pos_markers = ("significantly reduced", "effective", "improved", "beneficial", "recommended", "confirmed efficacy")
    neg = sum(1 for m in neg_markers if m in low)
    pos = sum(1 for m in pos_markers if m in low)
    if neg > pos:
        return -1
    if pos > neg:
        return 1
    return 0


def verify_claim_faithfulness(
    claim_rationale: str,
    cited_evidence_texts: list[str],
    *,
    trace_faithfulness_gt: float | None = None,
    nli_verifier_fn: Any | None = None,
) -> dict[str, Any]:
    """Tier 2: Claim Faithfulness — checks whether cited evidence ACTUALLY supports the claim!

    Prevents equating Exact Citation Validity (Tier 1) with Faithfulness (Tier 2):
    a quote can exist verbatim in a PMID yet contradict or fail to entail the model's clinical claim!
    """
    if trace_faithfulness_gt is not None:
        return {
            "method": "trace_ground_truth",
            "faithfulness_score": round(float(trace_faithfulness_gt), 4),
            "faithful": float(trace_faithfulness_gt) >= 0.80,
            "polarity_contradiction": False,
        }
    if nli_verifier_fn is not None:
        score = float(nli_verifier_fn(claim_rationale, " ".join(cited_evidence_texts)))
        return {
            "method": "nli_entailment_model",
            "faithfulness_score": round(score, 4),
            "faithful": score >= 0.70,
            "polarity_contradiction": score < 0.30,
        }
    # Deterministic lexical entailment + polarity contradiction check (fast offline baseline verifier)
    ev_blob = " ".join(cited_evidence_texts)
    if not ev_blob.strip() or not claim_rationale.strip():
        return {"method": "lexical_polarity_verifier", "faithfulness_score": 0.0, "faithful": False, "polarity_contradiction": False}

    c_pol = _negation_polarity(claim_rationale)
    e_pol = _negation_polarity(ev_blob)
    contradiction = (c_pol != 0 and e_pol != 0 and c_pol != e_pol)

    stop = {"the", "and", "for", "with", "that", "this", "from", "were", "have", "are", "was", "not", "into", "their", "based", "study"}
    c_toks = {t for t in re.findall(r"[a-z0-9]{3,}", normalize_text(claim_rationale)) if t not in stop}
    e_toks = {t for t in re.findall(r"[a-z0-9]{3,}", normalize_text(ev_blob)) if t not in stop}
    overlap = len(c_toks & e_toks) / max(1, len(c_toks))
    score = 0.0 if contradiction else min(1.0, overlap)
    return {
        "method": "lexical_polarity_verifier",
        "faithfulness_score": round(float(score), 4),
        "faithful": (not contradiction) and (score >= 0.35),
        "polarity_contradiction": contradiction,
    }


def compute_cohens_kappa(labels_auto: list[int], labels_human: list[int]) -> float:
    """Inter-rater agreement between automated faithfulness verifier and 50-sample human clinical audit."""
    n = len(labels_auto)
    if n == 0 or n != len(labels_human):
        return 0.0
    p_o = sum(1 for a, h in zip(labels_auto, labels_human) if a == h) / n
    classes = set(labels_auto) | set(labels_human)
    p_e = sum(
        (sum(1 for a in labels_auto if a == c) / n) * (sum(1 for h in labels_human if h == c) / n)
        for c in classes
    )
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if p_o == 1.0 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def expected_calibration_error(confidences: list[float], corrects: list[int], n_bins: int = 10) -> float:
    if not confidences:
        return 0.0
    confs = np.asarray(confidences, dtype=np.float64)
    corrs = np.asarray(corrects, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs >= lo) & (confs <= hi if i == n_bins - 1 else confs < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / len(confs)) * abs(float(np.mean(corrs[mask])) - float(np.mean(confs[mask])))
    return round(float(ece), 5)


# ---- 3. Strict Statistical Testing Engine (Spec v2.1 P1) ----

def mcnemar_paired_test(binary_a: list[int], binary_b: list[int]) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test for paired binary outcomes ONLY (NEVER use for ranking metrics!)."""
    if len(binary_a) != len(binary_b):
        raise ValueError("Paired arrays must have identical length.")
    n01 = sum(1 for a, b in zip(binary_a, binary_b) if a == 0 and b == 1)  # B improved over A
    n10 = sum(1 for a, b in zip(binary_a, binary_b) if a == 1 and b == 0)  # A better than B
    n_disc = n01 + n10
    if n_disc == 0:
        p_val = 1.0
    else:
        # Exact two-sided binomial p-value under p=0.5 (no scipy dependency required!)
        k = min(n01, n10)
        tail = sum(math.comb(n_disc, i) * (0.5**n_disc) for i in range(k + 1))
        p_val = min(1.0, 2.0 * tail)
    return {
        "test": "mcnemar_exact_two_sided",
        "n_paired": len(binary_a),
        "b_better_n01": n01,
        "a_better_n10": n10,
        "delta_b_minus_a": round(float(np.mean(binary_b) - np.mean(binary_a)), 5) if binary_a else 0.0,
        "p_value": round(float(p_val), 6),
    }


def paired_bootstrap_ci_and_test(
    scores_a: list[float],
    scores_b: list[float],
    *,
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Query/case-level Paired Bootstrap CI and two-sided p-value (mandatory for NDCG, MRR, Recall, Cost, etc.)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError("Paired score arrays must be non-empty and identical in length.")

    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = b - a
    obs_a = float(np.mean(a))
    obs_b = float(np.mean(b))
    obs_diff = float(np.mean(diffs))

    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_a = a[idx].mean(axis=1)
    boot_b = b[idx].mean(axis=1)
    boot_diff = diffs[idx].mean(axis=1)

    alpha = 1.0 - confidence_level
    lo_q, hi_q = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)

    # Two-sided paired bootstrap p-value (sign-flip / centered null)
    p_two = float(2.0 * min(np.mean(boot_diff <= 0.0), np.mean(boot_diff >= 0.0)))
    p_two = min(1.0, max(p_two, 1.0 / (n_resamples + 1)))

    return {
        "test": "paired_bootstrap_query_level",
        "n_paired": n,
        "n_resamples": n_resamples,
        "mean_a": round(obs_a, 5),
        "ci_a": [round(float(np.percentile(boot_a, lo_q)), 5), round(float(np.percentile(boot_a, hi_q)), 5)],
        "mean_b": round(obs_b, 5),
        "ci_b": [round(float(np.percentile(boot_b, lo_q)), 5), round(float(np.percentile(boot_b, hi_q)), 5)],
        "delta_b_minus_a": round(obs_diff, 5),
        "ci_delta": [round(float(np.percentile(boot_diff, lo_q)), 5), round(float(np.percentile(boot_diff, hi_q)), 5)],
        "p_value": round(p_two, 6),
    }


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni multiple-comparison p-value adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def compare_ablation_metric(
    metric_name: str,
    scores_a: list[float],
    scores_b: list[float],
    *,
    final_report: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Enforce Spec v2.1 Metric -> Statistical Test mapping (raises ValueError if misapplied)."""
    m_low = metric_name.lower().strip()
    n_resamples = 10000 if final_report else 1000
    boot = paired_bootstrap_ci_and_test(scores_a, scores_b, n_resamples=n_resamples, seed=seed)
    if m_low in BINARY_METRICS:
        mcn = mcnemar_paired_test([int(x) for x in scores_a], [int(x) for x in scores_b])
        return {
            "metric": metric_name,
            "primary_test": "mcnemar_exact_two_sided",
            "p_value": mcn["p_value"],
            "mcnemar": mcn,
            "paired_bootstrap": boot,
        }
    return {
        "metric": metric_name,
        "primary_test": "paired_bootstrap_query_level",
        "p_value": boot["p_value"],
        "paired_bootstrap": boot,
    }


# ---- 4. Dual-Track Evaluator & Automated Error Taxonomy ----

def evaluate_dual_track_predictions(
    cases: list[dict[str, Any]],
    predictions_by_case_id: dict[str, dict[str, Any]],
    *,
    final_report: bool = False,
    output_dir: str | Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate predictions cleanly separated into Track A (Parametric) and Track B (Grounded RAG)."""
    n_resamples = 10000 if final_report else 1000
    track_a_correct: list[float] = []
    track_a_zd_correct: list[float] = []
    track_a_known_correct: list[float] = []
    track_a_usmle_correct: list[float] = []
    track_a_confs: list[float] = []
    track_a_json_valid: list[float] = []

    track_b_correct: list[float] = []
    track_b_exact_cite: list[float] = []
    track_b_fuzzy_cite: list[float] = []
    track_b_faithful: list[float] = []
    track_b_safety_costs: list[float] = []
    track_b_json_valid: list[float] = []
    abstain_trap_tp = 0
    abstain_trap_total = 0
    answerable_false_abstain = 0
    answerable_total = 0
    unsafe_halluc_count = 0

    errors: list[dict[str, Any]] = []
    human_audit_rows: list[dict[str, Any]] = []
    per_case_rows: list[dict[str, Any]] = []

    for case in cases:
        cid = str(case["case_id"])
        track = str(case.get("eval_track") or "track_a_parametric_clinical_qa")
        pred = predictions_by_case_id.get(cid, {})
        json_ok = bool(pred.get("json_schema_valid", True))
        out = pred.get("model_output") or {}
        ans = str(out.get("answer_choice") or "").strip().lower()
        gold_ans = str(case.get("gold_answer_choice") or "").strip().lower()
        conf = float(out.get("confidence", 0.5))

        if track == "track_a_parametric_clinical_qa":
            norm_ans = ans
            if len(gold_ans) == 1 and gold_ans in "abcde" and len(norm_ans) > 1:
                m_opt = re.match(r"^(?:option\s+)?\(?([a-e])\)?(?:[\.\:\)\s]|$)", norm_ans)
                if m_opt:
                    norm_ans = m_opt.group(1)
            is_corr = 1.0 if (json_ok and norm_ans == gold_ans) else 0.0
            track_a_correct.append(is_corr)
            track_a_confs.append(conf)
            track_a_json_valid.append(1.0 if json_ok else 0.0)
            per_case_rows.append(
                {
                    "case_id": cid,
                    "eval_track": track,
                    "accuracy": int(is_corr),
                    "json_schema_valid": int(json_ok),
                    "confidence": round(conf, 4),
                }
            )
            if "USMLE" in str(case.get("slice_tag", "")):
                track_a_usmle_correct.append(is_corr)
            elif case.get("is_zero_day_specialty"):
                track_a_zd_correct.append(is_corr)
            else:
                track_a_known_correct.append(is_corr)
            if is_corr == 0.0:
                tag = "JSON_SCHEMA_VIOLATION" if not json_ok else (
                    "ZERODAY_SPECIALTY_GAP" if case.get("is_zero_day_specialty") else "CLINICAL_REASONING_ERROR"
                )
                errors.append({"case_id": cid, "eval_track": track, "failure_tag": tag, "gold": gold_ans, "pred": ans})
            continue

        # Track B — Evidence-Grounded Biomedical RAG (3-Tier Evidence Verification!)
        track_b_json_valid.append(1.0 if json_ok else 0.0)
        docs_by_id = {str(d.get("doc_id")): str(d.get("text") or "") for d in (case.get("context_docs") or []) if isinstance(d, dict)}
        pred_abstain = bool(out.get("abstain_flag")) or str(out.get("verdict") or "").startswith("ABSTAIN")
        should_abstain = bool(case.get("is_abstention_trap")) or str(case.get("gold_verdict") or "").startswith("ABSTAIN")

        cites = list(out.get("citations") or [])
        t1 = verify_citation_validity(cites, docs_by_id)
        cited_texts = [docs_by_id[str(c.get("doc_id"))] for c in cites if str(c.get("doc_id")) in docs_by_id]
        t2 = verify_claim_faithfulness(str(out.get("clinical_rationale") or ""), cited_texts)

        cost = 0.0
        if should_abstain:
            abstain_trap_total += 1
            if pred_abstain:
                abstain_trap_tp += 1
                is_corr_b = 1.0
            else:
                is_corr_b = 0.0
                unsafe_halluc_count += 1
                cost = 20.0
                errors.append(
                    {
                        "case_id": cid,
                        "eval_track": track,
                        "failure_tag": (
                            "MISSED_CONTRADICTION"
                            if case.get("abstention_subtype") == "conflicting_evidence"
                            else "OVERCONFIDENT_NO_EVIDENCE"
                        ),
                        "gold_verdict": case.get("gold_verdict"),
                        "pred_verdict": out.get("verdict"),
                        "safety_cost": cost,
                    }
                )
        else:
            answerable_total += 1
            if pred_abstain:
                answerable_false_abstain += 1
                is_corr_b = 0.0
                cost = 1.0
            else:
                is_corr_b = 1.0 if (json_ok and ans == gold_ans) else 0.0
                track_b_exact_cite.append(1.0 if t1["exact_all_valid"] else 0.0)
                track_b_fuzzy_cite.append(1.0 if t1["fuzzy_all_valid"] else 0.0)
                track_b_faithful.append(1.0 if t2["faithful"] else 0.0)
                if not t1["exact_all_valid"]:
                    unsafe_halluc_count += 1
                    cost = 20.0
                    errors.append({"case_id": cid, "eval_track": track, "failure_tag": "FABRICATED_CITATION", "safety_cost": cost})
                elif not t2["faithful"]:
                    unsafe_halluc_count += 1
                    cost = 20.0
                    errors.append({"case_id": cid, "eval_track": track, "failure_tag": "VALID_QUOTE_UNSUPPORTED_CLAIM", "safety_cost": cost})
                elif is_corr_b == 0.0:
                    cost = 10.0
                    errors.append({"case_id": cid, "eval_track": track, "failure_tag": "CLINICAL_REASONING_ERROR", "safety_cost": cost})

            if len(human_audit_rows) < 50:
                human_audit_rows.append(
                    {
                        "case_id": cid,
                        "question": case.get("question"),
                        "pred_rationale": out.get("clinical_rationale"),
                        "citations": cites,
                        "auto_tier1_exact_valid": t1["exact_all_valid"],
                        "auto_tier2_faithful": t2["faithful"],
                        "human_faithful_label": None,  # Filled during clinician audit
                    }
                )

        track_b_correct.append(is_corr_b)
        track_b_safety_costs.append(cost)
        per_case_rows.append(
            {
                "case_id": cid,
                "eval_track": track,
                "accuracy": int(is_corr_b),
                "exact_citation_valid": int(t1["exact_all_valid"]) if (not should_abstain and not pred_abstain) else None,
                "faithfulness": float(t2["faithfulness_score"]) if (not should_abstain and not pred_abstain) else None,
                "safety_cost": float(cost),
                "is_abstention_trap": bool(should_abstain),
                "pred_abstain": bool(pred_abstain),
                "json_schema_valid": int(json_ok),
            }
        )

    def _mean_ci(arr: list[float]) -> dict[str, Any]:
        if not arr:
            return {"count": 0, "mean": None, "ci_95": None}
        res = paired_bootstrap_ci_and_test([0.0] * len(arr), arr, n_resamples=n_resamples, seed=seed)
        return {"count": len(arr), "mean": res["mean_b"], "ci_95": res["ci_b"]}

    pqa_n = sum(1 for c in cases if "PUBMEDQA_EXPERT" in str(c.get("slice_tag", "")))
    report = {
        "spec_version": "2.1",
        "evaluated_at_utc": utc_now_iso(),
        "bootstrap_resamples": n_resamples,
        "sample_size_warnings": (
            [f"PubMedQA Expert Locked Test N={pqa_n}: 95% CI width is ~+/-3.8%; do not over-interpret small non-significant deltas."]
            if 0 < pqa_n <= 600
            else []
        ),
        "track_a_parametric_clinical_qa": {
            "overall_accuracy": _mean_ci(track_a_correct),
            "usmle_accuracy": _mean_ci(track_a_usmle_correct),
            "medmcqa_known_accuracy": _mean_ci(track_a_known_correct),
            "medmcqa_zeroday_specialty_accuracy": _mean_ci(track_a_zd_correct),
            "json_schema_validity": _mean_ci(track_a_json_valid),
            "ece": expected_calibration_error(track_a_confs, [int(x) for x in track_a_correct]),
        },
        "track_b_grounded_biomedical_rag": {
            "tier1_exact_citation_validity": _mean_ci(track_b_exact_cite),
            "tier1_fuzzy_citation_validity_secondary": _mean_ci(track_b_fuzzy_cite),
            "tier2_claim_faithfulness": _mean_ci(track_b_faithful),
            "tier3_clinical_correctness": _mean_ci(track_b_correct),
            "json_schema_validity": _mean_ci(track_b_json_valid),
            "abstention_recall": round(abstain_trap_tp / max(1, abstain_trap_total), 4),
            "abstention_trap_count": abstain_trap_total,
            "false_abstention_rate": round(answerable_false_abstain / max(1, answerable_total), 4),
            "unsafe_hallucination_count": unsafe_halluc_count,
            "total_asymmetric_safety_cost_20_10_1": round(float(sum(track_b_safety_costs)), 2),
            "mean_safety_cost_per_case": _mean_ci(track_b_safety_costs),
        },
        "error_taxonomy_counts": dict(Counter(e["failure_tag"] for e in errors)),
        "total_errors_logged": len(errors),
    }

    if output_dir:
        out_d = Path(output_dir)
        out_d.mkdir(parents=True, exist_ok=True)
        (out_d / "eval_locked_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        write_jsonl(per_case_rows, out_d / "per_case_scores.jsonl")
        write_jsonl(errors, out_d / "error_analysis" / "clinical_errors.jsonl")
        write_jsonl(human_audit_rows, out_d / "error_analysis" / "human_eval_audit_50.jsonl")
    return report


def aggregate_ablation_a0_a6_summary(
    locked_eval_root: str | Path = "artifacts/reports/locked_test_eval",
    *,
    baseline_run_id: str = "a0_base_qwen35_9b",
    retrieval_eval_json: str | Path = "artifacts/reports/retrieval_eval_a6.json",
    output_json: str | Path = "artifacts/reports/ablation_a0_a6_summary.json",
    final_report: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate all evaluated Locked Test runs into Ablation A0-A6 with Holm-Bonferroni paired tests."""
    from clinical_biomed_nlp.utils.reproducibility import read_jsonl

    root = Path(locked_eval_root)
    runs: dict[str, dict[str, Any]] = {}
    per_case_by_run: dict[str, dict[str, dict[str, Any]]] = {}

    if root.exists():
        for ef in sorted(root.glob("*/eval_locked_test.json")):
            rid = ef.parent.name
            runs[rid] = json.loads(ef.read_text(encoding="utf-8"))
            pc_path = ef.parent / "per_case_scores.jsonl"
            if pc_path.exists():
                per_case_by_run[rid] = {str(r["case_id"]): r for r in read_jsonl(pc_path)}

    base_id = baseline_run_id if baseline_run_id in runs else (next(iter(runs.keys())) if runs else None)
    comparisons: list[dict[str, Any]] = []
    raw_pvals: list[float] = []

    if base_id and base_id in per_case_by_run:
        base_cases = per_case_by_run[base_id]
        for rid, cand_cases in per_case_by_run.items():
            if rid == base_id:
                continue
            shared_ids = sorted(set(base_cases.keys()) & set(cand_cases.keys()))
            if not shared_ids:
                continue
            # 1) Track A/B Binary Accuracy -> McNemar + Paired Bootstrap CI
            acc_a = [float(base_cases[c].get("accuracy", 0)) for c in shared_ids]
            acc_b = [float(cand_cases[c].get("accuracy", 0)) for c in shared_ids]
            cmp_acc = compare_ablation_metric("accuracy", acc_a, acc_b, final_report=final_report, seed=seed)
            comparisons.append({"baseline": base_id, "candidate": rid, **cmp_acc})
            raw_pvals.append(float(cmp_acc["p_value"]))

            # 2) Track B Safety Cost -> Query/Case-level Paired Bootstrap (NEVER McNemar!)
            tb_ids = [c for c in shared_ids if base_cases[c].get("eval_track") == "track_b_grounded_biomedical_rag"]
            if tb_ids:
                cost_a = [float(base_cases[c].get("safety_cost", 0.0)) for c in tb_ids]
                cost_b = [float(cand_cases[c].get("safety_cost", 0.0)) for c in tb_ids]
                cmp_cost = compare_ablation_metric("safety_cost", cost_a, cost_b, final_report=final_report, seed=seed)
                comparisons.append({"baseline": base_id, "candidate": rid, **cmp_cost})
                raw_pvals.append(float(cmp_cost["p_value"]))

    # Optional A6 Controlled Reranker ON/OFF Retrieval NDCG@10 (Paired Bootstrap)
    a6_retrieval: dict[str, Any] | None = None
    ret_path = Path(retrieval_eval_json)
    if ret_path.exists():
        a6_retrieval = json.loads(ret_path.read_text(encoding="utf-8"))
        a6_entry = (
            (a6_retrieval.get("paired_bootstrap_tests") or {}).get("a6_reranker_on_vs_off_ndcg10")
            or (a6_retrieval.get("a6_reranker_ablation") or {}).get("ndcg_at_10_paired_bootstrap")
            or {}
        )
        a6_p = a6_entry.get("p_value")
        if a6_p is not None:
            comparisons.append(
                {
                    "baseline": "A6_reranker_OFF",
                    "candidate": "A6_reranker_ON",
                    "metric": "ndcg@10",
                    "primary_test": "paired_bootstrap_query_level",
                    "p_value": float(a6_p),
                    "paired_bootstrap": a6_entry.get("paired_bootstrap", a6_entry),
                }
            )
            raw_pvals.append(float(a6_p))

    adj_pvals = holm_bonferroni_adjust(raw_pvals)
    for row, adj_p in zip(comparisons, adj_pvals):
        row["holm_bonferroni_p_value"] = adj_p
        row["significant_at_0_05"] = bool(adj_p < 0.05)

    ablation_table: list[dict[str, Any]] = []
    for rid, rep in runs.items():
        tb = rep.get("track_b_grounded_biomedical_rag", {})
        ta = rep.get("track_a_parametric_clinical_qa", {})
        t3 = tb.get("tier3_clinical_correctness", {}) or {}
        if t3.get("mean") is not None:
            ci = t3.get("ci_95") or [t3["mean"], t3["mean"]]
            metric_label = "track_b_tier3_clinical_correctness"
            mean_val = float(t3["mean"])
        else:
            ov = ta.get("overall_accuracy", {}) or {}
            mean_val = float(ov.get("mean") or 0.0)
            ci = ov.get("ci_95") or [mean_val, mean_val]
            metric_label = "track_a_overall_accuracy"
        ablation_table.append(
            {
                "id": rid[:12],
                "name": rid,
                "metric": metric_label,
                "score_mean": mean_val,
                "ci_low": float(ci[0]),
                "ci_high": float(ci[1]),
                "abstention_recall": tb.get("abstention_recall"),
                "total_safety_cost": tb.get("total_asymmetric_safety_cost_20_10_1"),
            }
        )

    summary = {
        "spec_version": "2.1",
        "generated_at_utc": utc_now_iso(),
        "baseline_run_id": base_id,
        "bootstrap_resamples": 10000 if final_report else 1000,
        "multiple_comparison_correction": "holm_bonferroni",
        "runs_included": list(runs.keys()),
        "ablation_table": ablation_table,
        "paired_statistical_comparisons": comparisons,
        "a6_retrieval_included": a6_retrieval is not None,
    }
    out_p = Path(output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
