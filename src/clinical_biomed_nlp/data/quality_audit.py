"""8-Point SFT & DPO Dataset Quality Audit + 50-Pair Manual Audit Error Gate (NB01 / NB05)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np

from clinical_biomed_nlp.schemas import DataQualityAuditReport
from clinical_biomed_nlp.utils.reproducibility import normalize_text, sha256_text, utc_now_iso


def estimate_token_count(text: str, tokenizer: Any | None = None) -> int:
    """Count exact tokens if a Hugging Face tokenizer is supplied, else use ~1.3x word heuristic."""
    if not text:
        return 0
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    return max(1, int(round(len(text.split()) * 1.3)))


def _percentiles(values: list[int]) -> dict[str, float]:
    if not values:
        return {"p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p90": round(float(np.percentile(arr, 90)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "p99": round(float(np.percentile(arr, 99)), 1),
        "max": round(float(np.max(arr)), 1),
    }


def _row_context_text(row: dict[str, Any]) -> str:
    docs = row.get("context_docs") or []
    return "\n".join(str(d.get("text") or "").strip() for d in docs if isinstance(d, dict) and d.get("text"))


def audit_and_clean_datasets(
    datasets_by_name: dict[str, list[dict[str, Any]]],
    *,
    tokenizer: Any | None = None,
    min_track_b_context_tokens: int = 20,
    dpo_pairs: list[dict[str, Any]] | None = None,
    output_json: str | Path | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], DataQualityAuditReport]:
    """Run all 8 mandatory quality checks (Spec v2.1 Section 2.1) and return cleaned records + audit report.

    Enforces that PubMedQA pqa_unlabeled rows are NEVER passed into SFT training partitions.
    """
    raw_counts: dict[str, int] = {k: len(v) for k, v in datasets_by_name.items()}
    invalid_removed: dict[str, int] = {}
    empty_ctx_removed: dict[str, int] = {}
    label_err_removed: dict[str, int] = {}
    token_lengths_by_ds: dict[str, list[int]] = {}
    class_dist: dict[str, dict[str, int]] = {}
    cleaned: dict[str, list[dict[str, Any]]] = {}

    missing_attribution = 0
    synthetic_vs_expert: Counter[str] = Counter()
    unlabeled_sft_leakage = 0
    notes: list[str] = []

    for ds_name, rows in datasets_by_name.items():
        inv_c = 0
        ctx_c = 0
        lbl_c = 0
        tok_lens: list[int] = []
        lbl_counter: Counter[str] = Counter()
        spec_counter: Counter[str] = Counter()
        kept: list[dict[str, Any]] = []

        is_unlabeled_source = "unlabeled" in ds_name.lower()

        for row in rows:
            # Check 6: Source attribution completeness
            if not (row.get("source_dataset") and row.get("source_license") and row.get("data_tier")):
                missing_attribution += 1

            # Check 7: Track origin tier & block unlabeled from ever claiming SFT eligibility
            tier = str(row.get("data_tier") or "unknown")
            synthetic_vs_expert[tier] += 1
            if is_unlabeled_source or tier == "unlabeled_abstracts":
                # Keep separated strictly as corpus-only (never SFT); count if it falsely carried a train_sft tag
                if row.get("split") == "train_sft":
                    unlabeled_sft_leakage += 1
                continue

            question = str(row.get("question") or "").strip()
            answer = str(row.get("gold_answer_choice") or "").strip()
            track = str(row.get("eval_track") or "")
            options = row.get("options") or {}

            # Check 1: Invalid or incomplete QA fields
            if not question or not answer:
                inv_c += 1
                continue

            # Check 2: Empty / too-short context on Track B (Grounded RAG)
            ctx_text = _row_context_text(row)
            if track == "track_b_grounded_biomedical_rag":
                ctx_toks = estimate_token_count(ctx_text, tokenizer)
                if ctx_toks < min_track_b_context_tokens:
                    ctx_c += 1
                    continue

            # Check 3: Label & choice consistency
            if track == "track_a_parametric_clinical_qa":
                if not isinstance(options, dict) or answer not in options or not str(options.get(answer, "")).strip():
                    lbl_c += 1
                    continue
            elif "pubmedqa" in str(row.get("source_dataset", "")).lower() and "ragbench" not in str(row.get("source_dataset", "")).lower():
                if answer.lower() not in {"yes", "no", "maybe"}:
                    lbl_c += 1
                    continue

            # Check 4 & 5: Token length + class/specialty distribution
            full_text = f"{question}\n{ctx_text}\n{row.get('gold_rationale') or ''}"
            tok_lens.append(estimate_token_count(full_text, tokenizer))
            lbl_counter[answer.lower() if len(answer) <= 12 else "free_text"] += 1
            if row.get("medical_specialty"):
                spec_counter[str(row["medical_specialty"])] += 1

            kept.append(row)

        cleaned[ds_name] = kept
        invalid_removed[ds_name] = inv_c
        empty_ctx_removed[ds_name] = ctx_c
        label_err_removed[ds_name] = lbl_c
        token_lengths_by_ds[ds_name] = tok_lens
        class_dist[ds_name] = dict(lbl_counter.most_common(30))
        if spec_counter:
            class_dist[f"{ds_name}_specialties"] = dict(spec_counter.most_common(30))

    # Check 8: Duplicate / contradictory DPO preference pairs
    dpo_removed = 0
    if dpo_pairs:
        seen_pairs: set[tuple[str, str, str]] = set()
        for pair in dpo_pairs:
            p_h = sha256_text(str(pair.get("prompt") or ""))
            c_h = sha256_text(str(pair.get("chosen") or ""))
            r_h = sha256_text(str(pair.get("rejected") or ""))
            if not pair.get("prompt") or not pair.get("chosen") or not pair.get("rejected"):
                dpo_removed += 1
                continue
            if c_h == r_h:
                dpo_removed += 1
                continue
            if (p_h, c_h, r_h) in seen_pairs or (p_h, r_h, c_h) in seen_pairs:
                dpo_removed += 1
                continue
            seen_pairs.add((p_h, c_h, r_h))

    pubmedqa_three_way = {
        "pqa_artificial": {
            "raw_count": raw_counts.get("pubmedqa_pqa_artificial", 0),
            "cleaned_count": len(cleaned.get("pubmedqa_pqa_artificial", [])),
            "data_tier": "synthetic_heuristic",
            "allowed_in_sft_auxiliary": True,
        },
        "pqa_labeled": {
            "raw_count": raw_counts.get("pubmedqa_pqa_labeled", 0),
            "cleaned_count": len(cleaned.get("pubmedqa_pqa_labeled", [])),
            "data_tier": "expert_clinician_annotated",
            "allowed_in_train": False,
        },
        "pqa_unlabeled": {
            "raw_count": raw_counts.get("pubmedqa_pqa_unlabeled", 0),
            "cleaned_sft_count": len(cleaned.get("pubmedqa_pqa_unlabeled", [])),
            "data_tier": "unlabeled_abstracts",
            "allowed_in_sft": False,
        },
    }

    audit_passed = (missing_attribution == 0) and (unlabeled_sft_leakage == 0) and (
        pubmedqa_three_way["pqa_unlabeled"]["cleaned_sft_count"] == 0
    )
    if missing_attribution > 0:
        notes.append(f"Found {missing_attribution} records missing required source attribution fields.")
    if unlabeled_sft_leakage > 0:
        notes.append(f"CRITICAL: {unlabeled_sft_leakage} PubMedQA unlabeled records had train_sft tag!")

    report = DataQualityAuditReport(
        audited_at_utc=utc_now_iso(),
        dataset_counts_raw=raw_counts,
        pubmedqa_three_way_separation=pubmedqa_three_way,
        invalid_samples_removed=invalid_removed,
        empty_or_short_context_removed=empty_ctx_removed,
        label_consistency_errors_removed=label_err_removed,
        token_length_percentiles={k: _percentiles(v) for k, v in token_lengths_by_ds.items()},
        class_and_specialty_distribution=class_dist,
        source_attribution_missing_count=missing_attribution,
        synthetic_vs_expert_counts=dict(synthetic_vs_expert),
        dpo_duplicate_or_contradictory_removed=dpo_removed,
        unlabeled_sft_leakage_count=unlabeled_sft_leakage,
        audit_passed=audit_passed,
        notes=notes,
    )
    if output_json:
        out = Path(output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return cleaned, report


def evaluate_dpo_manual_audit_gate(
    audited_pairs: list[dict[str, Any]],
    *,
    max_length_ratio: float = 1.5,
    systematic_defect_abort_threshold: float = 0.15,
) -> dict[str, Any]:
    """Compute the 4 mandatory error rates on the 50-pair manual DPO audit sample (Spec v2.1 P1).

    Treats 50 pairs as an initial quality gate: if total defective rate > 15%, signals ABORT to fix generator.
    """
    n = len(audited_pairs)
    if n == 0:
        return {"sample_size": 0, "gate_passed": False, "reason": "Empty manual audit sample"}

    inverted = sum(1 for r in audited_pairs if bool(r.get("label_inverted")))
    length_excess = sum(
        1
        for r in audited_pairs
        if bool(r.get("excessive_length_ratio"))
        or (
            len(str(r.get("rejected") or "")) > 0
            and (
                max(len(str(r.get("chosen") or "")), len(str(r.get("rejected") or "")))
                / max(1, min(len(str(r.get("chosen") or "")), len(str(r.get("rejected") or ""))))
            )
            > max_length_ratio
        )
    )
    no_ev_delta = sum(1 for r in audited_pairs if bool(r.get("no_substantive_evidence_delta")))
    both_bad = sum(1 for r in audited_pairs if bool(r.get("both_wrong_or_unsupported")))
    any_defect = sum(
        1
        for r in audited_pairs
        if any(
            bool(r.get(k))
            for k in (
                "label_inverted",
                "excessive_length_ratio",
                "no_substantive_evidence_delta",
                "both_wrong_or_unsupported",
            )
        )
    )

    total_defect_rate = any_defect / n
    passed = total_defect_rate <= systematic_defect_abort_threshold
    return {
        "sample_size": n,
        "label_inversion_rate": round(inverted / n, 4),
        "excessive_length_ratio_rate": round(length_excess / n, 4),
        "no_substantive_evidence_delta_rate": round(no_ev_delta / n, 4),
        "both_wrong_or_unsupported_rate": round(both_bad / n, 4),
        "total_defective_pair_rate": round(total_defect_rate, 4),
        "systematic_defect_abort_threshold": systematic_defect_abort_threshold,
        "gate_passed": passed,
        "action": (
            "PROCEED_TO_DPO_TRAINING"
            if passed
            else "ABORT_AND_FIX_PREFERENCE_GENERATION_PIPELINE"
        ),
    }
