"""Unified clinical prompt templates and strict JSON parser for clinical_cds_v2 (Track A / B / C)."""

from __future__ import annotations

import json
import re
from typing import Any

from clinical_biomed_nlp.schemas import CitationItem, ClinicalModelOutput

SYSTEM_PROMPT_TRACK_A = (
    "You are a biomedical clinical reasoning assistant operating in Track A (Parametric Clinical QA). "
    "Respond ONLY with valid JSON matching schema clinical_cds_v2 containing keys: "
    "eval_track, answer_choice, clinical_rationale, confidence. Do not output markdown fences."
)

SYSTEM_PROMPT_TRACK_B = (
    "You are an evidence-grounded biomedical clinical decision support system operating in Track B (Grounded RAG). "
    "Base your verdict STRICTLY on the retrieved biomedical abstracts below. Every factual claim must cite an exact "
    "verbatim_quote copied directly from a provided doc_id. If evidence is missing or contradictory, you MUST set "
    "abstain_flag=true and verdict='ABSTAIN_INSUFFICIENT_EVIDENCE' or 'ABSTAIN_CONFLICTING_EVIDENCE'. "
    "Respond ONLY with valid JSON matching schema clinical_cds_v2."
)

SYSTEM_PROMPT_TRACK_C_VLM = (
    "You are a multimodal clinical visual question answering assistant (Track C). "
    "Answer strictly from observable visual findings in the provided medical image. "
    "If the question asks for non-visual laboratory values, EHR history, or does not match the image, "
    "you MUST set abstain_flag=true and verdict='ABSTAIN_INSUFFICIENT_VISUAL_EVIDENCE'. "
    "Respond ONLY with valid JSON matching schema clinical_cds_v2."
)


def format_track_a_prompt(record: dict[str, Any]) -> str:
    opts = record.get("options") or {}
    opt_lines = "\n".join(f"{k}. {v}" for k, v in sorted(opts.items()))
    return (
        f"Clinical Vignette:\n{record.get('question', '')}\n\n"
        f"Options:\n{opt_lines}\n\n"
        "Return strict JSON with keys: eval_track, answer_choice, clinical_rationale, confidence."
    )


def format_track_b_prompt(record: dict[str, Any], max_docs: int | None = None) -> str:
    docs = list(record.get("context_docs") or [])
    if max_docs is not None:
        docs = docs[:max_docs]
    doc_blocks = []
    for i, d in enumerate(docs, start=1):
        did = d.get("doc_id", f"DOC_{i}")
        doc_blocks.append(f"[{did}]\n{d.get('text', '')}")
    docs_str = "\n\n".join(doc_blocks) if doc_blocks else "[NO_RETRIEVED_DOCUMENTS]"
    return (
        f"Clinical Question:\n{record.get('question', '')}\n\n"
        f"Retrieved Biomedical Evidence:\n{docs_str}\n\n"
        "Return strict JSON with keys: eval_track, verdict, answer_choice, clinical_rationale, "
        "citations (list of {doc_id, verbatim_quote}), evidence_sufficiency, abstain_flag, confidence."
    )


def build_gold_target_json(record: dict[str, Any]) -> str:
    """Serialize ground-truth clinical record into canonical clinical_cds_v2 JSON for SFT/DPO."""
    track = str(record.get("eval_track") or "track_a_parametric_clinical_qa")
    if track == "track_a_parametric_clinical_qa":
        payload = {
            "eval_track": track,
            "answer_choice": str(record.get("gold_answer_choice") or ""),
            "clinical_rationale": str(record.get("gold_rationale") or "Supported by standard clinical reasoning."),
            "confidence": 0.90,
        }
        return json.dumps(payload, ensure_ascii=False)

    verdict = str(record.get("gold_verdict") or "SUPPORTED_YES")
    is_abstain = verdict.startswith("ABSTAIN")
    docs = record.get("context_docs") or []
    spans = record.get("gold_evidence_spans") or []
    citations = []
    if not is_abstain and docs and spans:
        citations.append({"doc_id": str(docs[0].get("doc_id", "DOC_1")), "verbatim_quote": str(spans[0])[:300]})
    payload = {
        "eval_track": track,
        "verdict": verdict,
        "answer_choice": str(record.get("gold_answer_choice") or ("maybe" if is_abstain else "")),
        "clinical_rationale": str(record.get("gold_rationale") or ""),
        "citations": citations,
        "evidence_sufficiency": (
            "CONFLICTING"
            if "CONFLICT" in verdict
            else ("INSUFFICIENT" if is_abstain else "SUFFICIENT")
        ),
        "abstain_flag": is_abstain,
        "confidence": 0.25 if is_abstain else 0.90,
    }
    return json.dumps(payload, ensure_ascii=False)


def render_chat_prompt(
    tokenizer_or_processor: Any,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = True,
    enable_thinking: bool = False,
) -> str:
    """Render chat messages while disabling Qwen3.5 default thinking mode for strict JSON latency/validity."""
    if hasattr(tokenizer_or_processor, "apply_chat_template"):
        try:
            return str(
                tokenizer_or_processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                    enable_thinking=enable_thinking,
                )
            )
        except TypeError:
            return str(
                tokenizer_or_processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                )
            )
    parts = [f"{m.get('role', 'user').upper()}:\n{m.get('content', '')}" for m in messages]
    return "\n\n".join(parts) + "\n"


def parse_clinical_json_output(
    raw_text: str,
    *,
    expected_track: str = "track_b_grounded_biomedical_rag",
) -> tuple[ClinicalModelOutput | None, bool, str | None]:
    """Parse and strictly validate LLM output against ClinicalModelOutput (clinical_cds_v2)."""
    text = (raw_text or "").strip()
    # Strip any residual <think>...</think> reasoning wrapper if emitted
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    # Strip optional code fences if emitted
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    if not candidate.startswith("{"):
        m = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
        candidate = m.group(0) if m else candidate

    try:
        obj = json.loads(candidate)
    except Exception as exc:
        return None, False, f"JSON parse error: {exc}"

    if not isinstance(obj, dict):
        return None, False, "Parsed JSON root is not an object"

    valid_tracks = {
        "track_a_parametric_clinical_qa",
        "track_b_grounded_biomedical_rag",
        "track_c_multimodal_clinical_vlm",
    }
    if obj.get("eval_track") not in valid_tracks:
        obj["eval_track"] = expected_track

    if obj.get("evidence_sufficiency") is not None:
        ev_norm = str(obj["evidence_sufficiency"]).strip().upper().replace(" ", "_")
        if ev_norm in {"SUFFICIENT", "INSUFFICIENT", "CONFLICTING", "NOT_APPLICABLE"}:
            obj["evidence_sufficiency"] = ev_norm
        elif "CONFLICT" in ev_norm:
            obj["evidence_sufficiency"] = "CONFLICTING"
        elif "INSUFF" in ev_norm:
            obj["evidence_sufficiency"] = "INSUFFICIENT"
        elif "SUFF" in ev_norm:
            obj["evidence_sufficiency"] = "SUFFICIENT"
        else:
            obj["evidence_sufficiency"] = "NOT_APPLICABLE"

    if obj.get("answer_choice") is None:
        obj["answer_choice"] = "abstain" if obj.get("abstain_flag") else ""
    else:
        obj["answer_choice"] = str(obj["answer_choice"]).strip()

    if obj.get("clinical_rationale") is None:
        obj["clinical_rationale"] = ""
    else:
        obj["clinical_rationale"] = str(obj["clinical_rationale"])

    if obj.get("confidence") is None:
        obj["confidence"] = 0.5
    else:
        try:
            c_val = float(obj["confidence"])
            if c_val > 1.0 and c_val <= 100.0:
                c_val = c_val / 100.0
            obj["confidence"] = max(0.0, min(1.0, c_val))
        except Exception:
            obj["confidence"] = 0.5

    raw_cites = obj.get("citations") or []
    parsed_cites = []
    if isinstance(raw_cites, list):
        for c in raw_cites:
            if isinstance(c, dict) and c.get("doc_id") and c.get("verbatim_quote"):
                parsed_cites.append(
                    CitationItem(
                        doc_id=str(c["doc_id"]),
                        verbatim_quote=str(c["verbatim_quote"]),
                    )
                )
    obj["citations"] = [c.model_dump() for c in parsed_cites]
    try:
        validated = ClinicalModelOutput.model_validate(obj)
        return validated, True, None
    except Exception as exc:
        return None, False, f"Schema validation error: {exc}"
