"""Immutable Pydantic v2 schemas and artifact contracts (Spec v2.1)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class KernelStatus(BaseModel):
    transformers_version: str | None = None
    transformers_qwen35_ready: bool = False
    bf16_supported: bool = False
    tf32_enabled: bool = False
    sdpa_sanity_passed: bool = False
    flash_attention_2_available: bool = False
    flash_linear_attention_available: bool = False
    causal_conv1d_available: bool = False
    liger_kernel_available: bool = False
    vllm_available: bool = False
    mlflow_available: bool = False
    faiss_available: bool = False


class HardwareProfile(BaseModel):
    spec_version: str = "2.1"
    verified_at_utc: str
    hostname: str
    platform_str: str
    python_version: str
    torch_version: str
    torch_cuda_version: str | None = None
    cuda_available: bool
    gpu_name: str
    vram_total_mib: int
    vram_free_mib: int
    vram_total_gib: float
    vram_free_gib: float
    driver_version: str
    compute_capability: str
    power_limit_w: str
    cpu_model: str
    cpu_physical_cores: int
    cpu_logical_cores: int
    ram_total_gib: float
    disk_free_gib: float
    selected_profile: str
    gate_status: Literal["PASS", "WARN_FALLBACK_40GB", "WARN_UNDER_SPEC_BENCHMARK_ONLY", "CPU_ONLY"]
    kernels: KernelStatus
    disk_io_summary: dict[str, Any] = Field(default_factory=dict)


class PilotAdmissionResult(BaseModel):
    """Dynamic runtime Pilot Admission Gate result (explicitly NOT a full-epoch stability guarantee)."""

    workload_tag: str
    model_id: str
    seq_len: int
    batch_size: int
    pilot_steps_requested: int
    pilot_steps_completed: int
    role: Literal["admission_gate_only_not_full_training_guarantee"] = (
        "admission_gate_only_not_full_training_guarantee"
    )
    runtime_free_vram_gib: float
    minimum_free_vram_gib: float
    safety_margin_gib: float
    effective_ceiling_gib: float
    peak_vram_allocated_gib: float
    peak_vram_reserved_gib: float
    no_oom: bool
    optimizer_step_succeeds: bool
    passed: bool
    rejection_reason: str | None = None
    sec_per_step: float | None = None
    tokens_per_sec: float | None = None
    avg_power_w: float = 0.0
    energy_wh: float = 0.0


class ModelPreflightReport(BaseModel):
    """6-Step Model Preflight Gate report verified live before training (NB00)."""

    spec_version: str = "2.1"
    verified_at_utc: str
    model_id: str
    hf_revision_sha: str
    license: str | None = None
    tokenizer_vocab_size: int | None = None
    has_chat_template: bool = False
    architecture_class: str
    model_type: str
    num_hidden_layers: int | None = None
    hidden_size: int | None = None
    vocab_size: int | None = None
    total_params_billions: float = 0.0
    has_hybrid_linear_or_deltanet_layers: bool = False
    has_full_attention_layers: bool = False
    vision_modules_detected: list[str] = Field(default_factory=list)
    verified_exclude_modules: list[str] = Field(default_factory=list)
    verified_lora_target_leaf_names: list[str] = Field(default_factory=list)
    precision_validated: str = "bfloat16"
    precision_finite_ok: bool = False
    kernel_compatibility: dict[str, Any] = Field(default_factory=dict)
    smoke_test_passed: bool = False
    smoke_loss_values: list[float] = Field(default_factory=list)
    smoke_grad_norm: float | None = None
    smoke_weights_updated: bool = False
    smoke_peak_allocated_gib: float = 0.0
    smoke_peak_reserved_gib: float = 0.0
    pilot_results: list[PilotAdmissionResult] = Field(default_factory=list)
    overall_gate_status: Literal["PASS", "FAIL"] = "FAIL"
    failure_reasons: list[str] = Field(default_factory=list)


class DataQualityAuditReport(BaseModel):
    """8-Point SFT & DPO Dataset Quality Audit report (NB01)."""

    spec_version: str = "2.1"
    audited_at_utc: str
    dataset_counts_raw: dict[str, int]
    pubmedqa_three_way_separation: dict[str, dict[str, Any]]
    invalid_samples_removed: dict[str, int]
    empty_or_short_context_removed: dict[str, int]
    label_consistency_errors_removed: dict[str, int]
    token_length_percentiles: dict[str, dict[str, float]]
    class_and_specialty_distribution: dict[str, dict[str, int]]
    source_attribution_missing_count: int
    synthetic_vs_expert_counts: dict[str, int]
    dpo_duplicate_or_contradictory_removed: int = 0
    unlabeled_sft_leakage_count: int = 0
    audit_passed: bool = True
    notes: list[str] = Field(default_factory=list)


class GlobalSpecialtyExclusionManifest(BaseModel):
    """Cross-dataset Zero-Day Specialty exclusion record across MedMCQA + PubMedQA + RAGBench."""

    spec_version: str = "2.1"
    created_at_utc: str
    held_out_specialty_keywords: list[str]
    excluded_counts_by_dataset: dict[str, int]
    excluded_counts_by_specialty: dict[str, int]
    excluded_sample_sha256_preview: list[str] = Field(default_factory=list)
    manifest_sha256: str


class ClinicalRecord(BaseModel):
    """Unified normalized record for Train / Val / Showcase / Locked Test."""

    case_id: str
    eval_track: Literal["track_a_parametric_clinical_qa", "track_b_grounded_biomedical_rag"]
    source_dataset: str
    source_license: str
    data_tier: str
    case_sha256: str
    split: Literal["train_sft", "val_calib", "showcase_pool", "locked_test"]
    slice_tag: str
    medical_specialty: str | None = None
    is_zero_day_specialty: bool = False
    is_abstention_trap: bool = False
    abstention_subtype: Literal["none", "missing_evidence", "conflicting_evidence"] = "none"
    evidence_depth_bucket: Literal[
        "NOT_APPLICABLE_TRACK_A",
        "SHALLOW_LE_512",
        "MEDIUM_513_2048",
        "DEEP_2049_8192",
        "ULTRA_DEEP_8193_16384",
    ] = "NOT_APPLICABLE_TRACK_A"
    gold_evidence_token_offset: int | None = None
    question: str
    options: dict[str, str] = Field(default_factory=dict)
    context_docs: list[dict[str, Any]] = Field(default_factory=list)
    pmids: list[str] = Field(default_factory=list)
    gold_verdict: str
    gold_answer_choice: str
    gold_rationale: str | None = None
    gold_evidence_spans: list[str] = Field(default_factory=list)


class UnifiedSplitManifest(BaseModel):
    """Frozen anti-leakage split manifest governing NB01 -> NB07."""

    spec_version: str = "2.1"
    manifest_id: str = "biomed_split_v1"
    created_at_utc: str
    seed: int = 42
    mode: str
    source_attribution: dict[str, Any]
    global_specialty_exclusion_sha256: str
    partition_counts: dict[str, int]
    pubmedqa_labeled_stratified_counts: dict[str, dict[str, int]]
    dedup_removed_counts: dict[str, int]
    leakage_invariants: dict[str, bool]
    showcase_pool_path: str
    locked_test_path: str
    train_sft_path: str
    val_calib_path: str
    stage_timings_s: dict[str, float] = Field(default_factory=dict)
    manifest_sha256: str


class DpoStep0ParityCheck(BaseModel):
    dtype: str
    attention_backend: str
    max_abs_error: float
    mean_abs_error: float
    cosine_similarity: float
    kl_divergence: float
    preflight_tolerance_passed: bool


class CheckpointMeta(BaseModel):
    """Provenance contract linking trained checkpoints to evaluation & showcase."""

    spec_version: str = "2.1"
    run_id: str
    curriculum_tier: Literal["level1_core", "level2_advanced", "level3_research"]
    mlflow_run_id: str | None = None
    base_model_id: str
    base_model_revision_sha: str
    training_stage: str
    dpo_reference_checkpoint_sha256: str | None = None
    dpo_step0_parity_check: DpoStep0ParityCheck | None = None
    excluded_modules_verified: list[str] = Field(default_factory=list)
    weights_sha256: str
    trained_at_utc: str
    trained_on_device: str
    vram_total_gib: float
    peak_vram_allocated_gib: float
    peak_vram_reserved_gib: float
    precision: str
    kernels_verified: dict[str, bool] = Field(default_factory=dict)
    split_manifest_sha256: str
    global_specialty_exclusion_sha256: str
    calibration: dict[str, Any] = Field(default_factory=dict)


class CitationItem(BaseModel):
    doc_id: str
    verbatim_quote: str
    exact_substring_valid: bool = False
    fuzzy_match_ratio: float = 0.0


class ClinicalModelOutput(BaseModel):
    eval_track: Literal[
        "track_a_parametric_clinical_qa",
        "track_b_grounded_biomedical_rag",
        "track_c_multimodal_clinical_vlm",
    ]
    verdict: str | None = None
    answer_choice: str
    clinical_rationale: str
    citations: list[CitationItem] = Field(default_factory=list)
    evidence_sufficiency: Literal["SUFFICIENT", "INSUFFICIENT", "CONFLICTING", "NOT_APPLICABLE"] = (
        "NOT_APPLICABLE"
    )
    abstain_flag: bool = False
    confidence: float = Field(ge=0.0, le=1.0)


class ClinicalInferenceResult(BaseModel):
    schema_version: str = "clinical_cds_v2"
    eval_track: Literal[
        "track_a_parametric_clinical_qa",
        "track_b_grounded_biomedical_rag",
        "track_c_multimodal_clinical_vlm",
    ]
    case_id: str
    checkpoint_run_id: str
    device_active: str
    retrieved_docs: list[dict[str, Any]] = Field(default_factory=list)
    model_output: ClinicalModelOutput
    latency_ms: dict[str, float] = Field(default_factory=dict)
    verification: dict[str, Any] = Field(default_factory=dict)


class VlmSplitManifest(BaseModel):
    """Frozen image+text anti-leakage manifest for optional Track C Multimodal Clinical VLM (NB08)."""

    spec_version: str = "2.1"
    manifest_id: str = "biomed_vlm_track_c_v1"
    created_at_utc: str
    seed: int = 42
    datasets_included: list[str]
    dhash_hamming_threshold: int = 4
    partition_counts: dict[str, int]
    dedup_removed_counts: dict[str, int]
    leakage_invariants: dict[str, bool]
    vlm_train_path: str
    vlm_val_path: str
    vlm_showcase_pool_path: str
    vlm_locked_test_path: str
    manifest_sha256: str
