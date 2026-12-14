# 01 — SYSTEM ARCHITECTURE, TIERED CURRICULUM & INTERFACE CONTRACTS (MODULE NLP — v2.1)

**Project:** Clinical Decision Support & Anti-Hallucination Biomedical RAG × NVIDIA A100 PCIe 80GB Web Lab (AI Engineer Course Platform — Module NLP)  
**Document Scope:** Master System Architecture, Locked Decisions (D1–D7), 3-Tier Curriculum Scope (`CORE / ADVANCED / RESEARCH`), Source Attribution Registry, 8-Notebook Runbook (`NB00 → NB07`) & Immutable Artifact Contracts  
**Execution Target:** Trực tiếp trên máy chủ **Web Lab NVIDIA A100 PCIe 80 GB** (`80 GB` thập phân ≈ `74.5–80.0 GiB` nhị phân HBM2e, `1,935 GB/s`, `312 TFLOPS BF16`, `SM80`, `300W TDP` — xác minh thực tế qua **Hardware + Model Preflight Gate** tại `NB00`; tự động có profile fallback `A100 40 GB`)  
**Safety Disclaimer:** `CLINICAL DECISION SUPPORT RESEARCH PROTOTYPE — NOT A CERTIFIED MEDICAL DEVICE`  
**Status:** System Design Specification v2.1 — **Implementation Readiness Review Ready** *(Chỉ chuyển sang trạng thái xác nhận triển khai sau khi chạy Preflight & Pilot trên GPU thật và đúng HF revision)*

---

## 1. Bảng Quyết Định Chiến Lược (Locked Decisions D1–D7)

| Mã | Hạng mục | Phương án đã thống nhất (v2.0) | Ràng buộc kỹ thuật bắt buộc |
|---|---|---|---|
| **D1** | **Tổ chức Quy mô 3 Cấp độ Đào tạo (Tiered Scope)** | Tách thành 3 tầng rõ ràng trên cùng một bài toán Biomedical RAG/QA:<br>• **Level 1 (CORE — Bắt buộc):** Fine-tuning cơ bản (`Qwen3.5-9B` LoRA + `4B` baseline + `QLoRA` đối chứng + bài tập thay đổi siêu tham số).<br>• **Level 2 (ADVANCED — Trọng tâm A100):** Biomedical RAG (`BM25` vs `Qwen3-Embedding-4B` + `Qwen3-Reranker-4B` pretrained cố định revision/prompt/pool) + **DPO Anti-Hallucination** + **Abstention Gate** + **Ablation `A0–A6`**.<br>• **Level 3 (RESEARCH / A100 80 GB SHOWCASE — Pilot-Gated):** Chứng minh **4 trụ cột A100 80 GB** (`1. Model Scale: 9B vs 27B LoRA`, `2. Fine-tuning Depth: LoRA vs 9B Full-FT`, `3. Context Length: 2K→16K`, `4. Training Efficiency: VRAM/Power/Time-to-Target/vLLM`). | Học viên hoàn thành sản phẩm ở Level 1–2 **không bị chặn** bởi 27B/Full-FT; nhưng **A100 80 GB Showcase bắt buộc có ít nhất 1 workload phân biệt 80 GB đã PASS Pilot** (ưu tiên `27B BF16 LoRA` làm mỏ neo chính nếu `9B Full-FT` không đạt Pilot, tuyệt đối không để Showcase tụt về chỉ còn `9B LoRA`). |
| **D2** | **Chiến lược Bộ dữ liệu & Phân tách Nghiêm ngặt** | 5 bộ dữ liệu y sinh mở thương mại: `MedMCQA` (`Apache 2.0`), `PubMedQA` (`MIT`), `RAGBench` (`CC BY 4.0`), `BEIR/TREC-COVID` (`CC BY-SA 4.0`), `MedQA-USMLE` (`CC BY 4.0`). | **Phân tách rõ 3 nhóm trong `PubMedQA`:** `pqa_artificial` (211K, nhãn tự động — chỉ dùng auxiliary train có gắn cờ), `pqa_labeled` (1,000 chuyên gia — chia `Val 300 / Showcase 200 / Locked Test 500`, cấm vào Train), `pqa_unlabeled` (61K — **cấm tuyệt đối vào SFT**, chỉ tùy chọn làm corpus retrieval). |
| **D3** | **Hệ Model 2026 & Model Preflight Gate Bắt buộc** | Dùng hệ `Qwen3.5` (`4B / 9B / 27B / optional 35B-A3B`) + `Qwen3-Embedding-4B` + `Qwen3-Reranker-4B` *(pretrained 32K cho A6 — cố định revision/prompt/pool/top-k; fine-tune tùy chọn)* + `BM25` *(bắt buộc)* + `BiomedBERT-512` *(tùy chọn riêng cho tác vụ **discriminative**, không so trực tiếp với generative LLM)*. | **Cấm giả định tên module hay kernel trên giấy!** `NB00` bắt buộc chạy **Model Preflight Gate** kiểm tra trực tiếp `revision SHA`, `config.json`, cây module (`vision_tower/visual/merger`), kernel `FA2/FLA/Liger`, và forward/backward smoke test trên GPU thật trước khi huấn luyện. |
| **D4** | **Pilot Admission Gate Động (Tách khỏi Full Training Acceptance)** | Không khóa cứng thời gian chạy `45–60 phút`, không dùng hằng số `74.0 GiB` mù cho mọi máy, và **không coi Pilot 20 steps là cam kết ổn định cả epoch**. | Công thức động tại runtime: $\text{Pilot Pass} \iff (\text{peak\_reserved} \le \text{VRAM}_{\text{usable}} - \text{safety\_margin}) \land \text{no OOM} \land \text{optimizer step succeeds}$, kèm `minimum_free_vram_gib` và tách biệt thời gian 7 khâu (`download / audit / index / train / dpo / eval / export`). |
| **D5** | **Đánh Giá 2 Luồng (Dual-Track) & 3 Cấp Bằng Chứng** | Tách biệt rõ **Track A (Closed-Book Parametric QA: `MedQA-USMLE` + `MedMCQA`)** khỏi **Track B (Open-Book Grounded RAG: `PubMedQA` + `RAGBench` + `TREC-COVID` + `Abstention Trap`)**. | Không ép `MedQA-USMLE` tìm PMID trong `TREC-COVID` (vốn chỉ là y văn COVID-19). Trên Track B tách rạch ròi 3 cấp: *(1) Citation Validity* (`Exact` chính, `Fuzzy` phụ), *(2) Claim Faithfulness* (`NLI/TRACe` + audit thủ công 50 mẫu), *(3) Clinical Correctness*. |
| **D6** | **Tách Biệt `Showcase Pool` khỏi `Locked Test` & Kiểm Định Thống Kê Chuẩn** | Đóng băng riêng `biomed_showcase_pool_v1.json` (demo/UI) và `biomed_locked_test_v1.json` (chấm công bố 1 lần; stratified `300/200/500` trên `PubMedQA Labeled`). | **Cấm dùng McNemar cho ranking metrics (`NDCG@10`, `MRR`, `Recall@k`)!** Áp dụng đúng bảng ánh xạ metric → test (McNemar chỉ cho binary paired; Query/Case-level Paired Bootstrap cho ranking/continuous) + **Holm-Bonferroni correction** (`1K` quick / `10K` final resamples) + cảnh báo độ rộng CI trên `N=500`. |
| **D7** | **Quản trị Thực nghiệm & Nghiệm thu Đa chiều** | Mọi run ghi đồng thời vào **MLflow cục bộ (`artifacts/mlruns`)** + `metrics.jsonl` + `checkpoint_meta.json` (`SHA-256` + `HF revision`). | Nghiệm thu theo **10 tiêu chí thực chứng** (Data, Training, Optimization, GPU Telemetry, Before/After, SFT vs DPO, RAG Before/After, Locked Eval, Reproducibility, Showcase) + **bài tập học viên tự đổi siêu tham số (`LR / Batch / LoRA r`) và giải thích kết quả**. |

---

## 2. Sổ Đăng Ký Nguồn Dữ Liệu & Phân Tách Vai Trò (Source Attribution Registry)

| Bộ dữ liệu | Hugging Face ID | Quy mô & Phân loại Nguồn | Giấy phép | Vai trò Chính thức (Track A / Track B) |
|---|---|---|---|---|
| **MedMCQA** | `openlifescienceai/medmcqa` | **~194,000 câu hỏi** (21 chuyên khoa, `human_exam_curated`) | **Apache 2.0** | **Track A:** Train/Val SFT (18 chuyên khoa Known) + Locked Test **Zero-Day Specialties** (3 chuyên khoa khóa xuyên bộ dữ liệu). |
| **PubMedQA** | `qiaojin/PubMedQA` | • `pqa_artificial`: **211,269** *(nhãn tự động `synthetic_heuristic`)*<br>• `pqa_labeled`: **1,000** *(chuyên gia bác sĩ gắn nhãn)*<br>• `pqa_unlabeled`: **61,249** *(chưa có nhãn)* | **MIT** | • `artificial`: Auxiliary Train SFT (có gắn cờ nguồn).<br>• `labeled`: **Track B** — chia cứng `Val 300 / Showcase 200 / Locked Test 500` (**0% vào Train**).<br>• `unlabeled`: **Cấm vào SFT** (chỉ tùy chọn mở rộng retrieval corpus). |
| **RAGBench (Biomed)** | `galileo-ai/ragbench` (`pubmedqa`, `covidqa`) | **~20K+ mẫu RAG** có nhãn **TRACe** mức câu (*Relevance, Faithfulness, Completeness*) | **CC BY 4.0** | **Track B:** Nguồn thô cho pipeline xây dựng & kiểm toán cặp **DPO Preference** + chấm **Claim Faithfulness**. |
| **BEIR / TREC-COVID** | `BeIR/trec-covid` | **171,332 bài báo CORD-19** + truy vấn & qrels đánh giá | **CC BY-SA 4.0** | **Track B:** Kho y văn lập chỉ mục FAISS GPU & đánh giá `NDCG@10 / Recall@10` (**cấm đưa test qrels vào hard-negative mining!**). |
| **MedQA-USMLE** | `GBaker/MedQA-USMLE-4-options` | **~11,500–12,723 bệnh án** thi chứng chỉ bác sĩ Mỹ | **CC BY 4.0** | **Track A:** Tập **Locked Gold Test** độc lập đánh giá suy luận bệnh án dài (không ép trích dẫn `TREC-COVID`). |

---

## 3. Kiến Trúc Tổng Thể Hệ Thống 3 Tầng × 8 Notebooks (`NB00 → NB07`)

```mermaid
flowchart TB
    subgraph CORE["LEVEL 1 — CORE (BẮT BUỘC CHO MỌI HỌC VIÊN)"]
        NB0["NB00: Hardware + Model Preflight Gate (SM80, HF SHA, Module Tree, Smoke Test)"]
        NB1["NB01: 5-Dataset Download, 8-Point Quality Audit, Global Specialty & Leakage Lock"]
        NB3["NB03: Core SFT Training (Qwen3.5-9B LoRA vs 4B vs QLoRA A2 + Student Sensitivity Lab)"]
        NB6["NB06: Dual-Track Evaluation, Ablation A0-A6, Bootstrap CI & Clinical Error Analysis"]
        NB7["NB07: Showcase Pool Demo & 1-Click Media Kit ZIP (Offline Ready)"]
    end

    subgraph ADV["LEVEL 2 — ADVANCED (TRỌNG TÂM A100: RAG & ANTI-HALLUCINATION)"]
        NB2["NB02: Biomedical Retrieval (BM25 vs Qwen3-Embedding-4B + Pretrained Reranker A6 + FAISS 171K)"]
        NB5["NB05: DPO Alignment (Exact Frozen SFT Ref + Audited Preferences) & Abstention Calibration"]
    end

    subgraph RES["LEVEL 3 — RESEARCH (PILOT-GATED A100 80 GB FRONTIER)"]
        NB4["NB04: Pilot-Gated 9B Full-FT, 27B BF16 LoRA/DPO, Context 4K-16K, Kernel & vLLM HBM2e"]
    end

    subgraph STORE["IMMUTABLE ARTIFACT STORE & MLFLOW REGISTRY"]
        REG["MLflow Runs + manifests/ (Global Exclusion, Locked Test, Showcase Pool) + checkpoints/ + media_kit/"]
    end

    NB0 --> NB1
    NB1 --> NB3 --> NB6 --> NB7
    NB1 --> NB2 --> NB5 --> NB6
    NB3 --> NB5
    NB3 --> NB4 --> NB6

    NB1 --> REG
    NB2 --> REG
    NB3 --> REG
    NB4 --> REG
    NB5 --> REG
    NB6 --> REG
    NB7 --> REG
```

---

## 4. Lộ Trình 8 Notebooks Chuẩn Hóa (`NB00 → NB07`)

| Notebook | Cấp độ | Trạng thái | Mục tiêu cốt lõi | Đầu ra kiểm chứng |
|---|---|---|---|---|
| **`NB00_env_and_model_preflight.ipynb`** | CORE | **Bắt buộc** | Xác minh GPU A100, driver, kernel (`FA2/FLA/Liger/vLLM`) **VÀ chạy Model Preflight Gate** (kiểm tra `revision SHA`, `config.json`, tên module thực tế, smoke forward/backward, đo `allocated/reserved GiB`). | `weblab_hardware_profile.json`, `model_preflight_report.json` |
| **`NB01_data_audit_and_anti_leakage.ipynb`** | CORE | **Bắt buộc** | Tải 5 tập dữ liệu, chạy **8-Point Dataset Quality Audit**, tách 3 nhánh `PubMedQA`, lọc trùng 3 tầng + **`global_specialty_exclusion_manifest`** xuyên mọi dataset, tách cứng `Val / Showcase Pool / Locked Test`. | `biomed_split_v1.json`, `global_specialty_exclusion_manifest.json`, `biomed_showcase_pool_v1.json`, `data_quality_audit.json` |
| **`NB02_retrieval_embedding_reranking.ipynb`** | ADVANCED | **Bắt buộc ở Level 2** | Chạy `BM25` baseline; huấn luyện **`Qwen3-Embedding-4B`** (Contrastive Batch Wall + Hard-Negative Mining chỉ trên Train queries); gắn **`Qwen3-Reranker-4B` pretrained** cho **Ablation `A6`**; dựng FAISS GPU 171K bài báo. | `checkpoints/qwen3_embed_4b*/`, `indices/trec_covid_qwen3_4b.faiss`, báo cáo `NDCG@10` |
| **`NB03_llm_sft_lora_and_qlora.ipynb`** | CORE | **Bắt buộc** | Huấn luyện SFT lõi (**`Qwen3.5-9B` BF16 LoRA**), đối chứng `Qwen3.5-4B` và **Ablation `A2` (`4-bit QLoRA` vs `BF16 LoRA` cùng data/steps)**; bài tập học viên tự đổi `LR / Batch / LoRA r` và phân tích độ nhạy. | `checkpoints/qwen35_9b_bf16_lora_core/`, `checkpoints/qwen35_9b_qlora_4bit_a2/`, MLflow loss/grad curves |
| **`NB04_full_ft_and_gpu_optimization.ipynb`** | RESEARCH | **Advanced / A100 80GB Showcase** | Chạy **Pilot Memory & Timing Probe (`2K → 16K`)**, sau đó chạy các workload vượt trần 40 GB: **`Qwen3.5-9B` Full-FT BF16**, **`Qwen3.5-27B` BF16 LoRA**, **Context Ladder (`512 → 16K`)**, **Kernel Ablation (`FP32` vs `BF16` vs `FA2+FLA+Liger`)**, **vLLM HBM2e (`1,935 GB/s`)**, optional `35B-A3B` probe. | `checkpoints/qwen35_9b_full_ft_bf16/`, `checkpoints/qwen35_27b_bf16_lora_sft/`, `benchmark_a100_80gb.json` |
| **`NB05_dpo_alignment_and_abstention.ipynb`** | ADVANCED | **Bắt buộc ở Level 2** | Dựng & kiểm toán cặp DPO từ `RAGBench` + Abstention pairs (xuất 50 mẫu manual audit); **đóng băng chính xác SFT checkpoint làm Reference** (`merge_sft_then_fresh_dpo_lora` + `precompute_ref_log_probs` + kiểm chứng `step0_logit_equivalence`); train DPO trên `9B` *(và `27B` nếu Pilot PASS)*; hiệu chuẩn cổng `ABSTAIN` chỉ trên `Val`. | `dpo_preferences_audited_v1.json`, `checkpoints/qwen35_{9b,27b}_sft_dpo_grounded/` |
| **`NB06_evaluation_benchmark_and_error_analysis.ipynb`** | CORE | **Bắt buộc** | Mở `Locked Test` **1 lần duy nhất**: chấm **Dual-Track (Track A vs Track B)**, bảng **Ablation `A0–A6`**, 3 cấp đánh giá bằng chứng, **Bootstrap 95% CI + McNemar test**, tổng hợp hiệu năng GPU (`Quality vs Compute Budget`, năng lượng/chi phí), và xuất **Clinical Error Analysis**. | `artifacts/reports/locked_test_eval/*/eval_locked_test.json`, `ablation_a0_a6_summary.json`, `error_analysis/` |
| **`NB07_showcase_and_media_kit.ipynb`** | CORE | **Bắt buộc** | Chạy demo trực quan **chỉ trên `Showcase Pool`** (không đụng `Locked Test`), dựng **5 biểu đồ 1080p thực đo** + **Clip MP4 / HTML Clinical Audit** so sánh song song + đóng gói **`artifacts/nlp_demo_media_kit.zip`** tải 1-click về máy cá nhân. | `artifacts/media_kit/*`, `artifacts/nlp_demo_media_kit.zip` |
| **`NB08_multimodal_clinical_vlm.ipynb`** | OPTIONAL TRACK C | **Tùy chọn (Bật/Tắt độc lập)** | Mở rộng đa phương thức trên chính **`Qwen/Qwen3.5-9B` VLM** (`PathVQA` + `VQA-RAD`, tùy chọn `PMC-VQA`) với lọc trùng ảnh `SHA-256 + dHash`, thang độ phân giải visual tokens (`V1–V3`), và **Visual Hallucination / Abstention Trap (`ABSTAIN_INSUFFICIENT_VISUAL_EVIDENCE`)**. Không ảnh hưởng `NB00–NB07` hay bảng Ablation `A0–A6`. | `artifacts/manifests/vlm_*`, `checkpoints/qwen35_9b_vlm_track_c/`, báo cáo Track C |

---

## 5. Hợp Đồng Dữ Liệu Bất Biến (Immutable Artifact Contracts v2.0)

### 5.1 `checkpoint_meta.json` (Bổ sung `hf_revision_sha`, `allocated/reserved GiB`, `mlflow_run_id`)
```json
{
  "run_id": "qwen35_9b_sft_dpo_grounded",
  "curriculum_tier": "level2_advanced",
  "mlflow_run_id": "<mlflow-uuid>",
  "base_model_id": "Qwen/Qwen3.5-9B",
  "base_model_revision_sha": "<exact-hf-commit-sha-verified-in-NB00>",
  "training_stage": "sft_merged_plus_dpo_antihallucination",
  "dpo_reference_checkpoint_sha256": "<exact-sha256-of-frozen-sft-checkpoint>",
  "dpo_step0_parity_check": {
    "dtype": "bfloat16",
    "attention_backend": "flash_attention_2_plus_fla",
    "max_abs_error": 0.0,
    "mean_abs_error": 0.0,
    "kl_divergence": 0.0,
    "preflight_tolerance_passed": true
  },
  "excluded_modules_verified": ["visual", "merger", "lm_head"],
  "weights_sha256": "<64-char-hex>",
  "trained_at_utc": "<ISO-8601>",
  "trained_on_device": "<exact torch.cuda.get_device_name(0)>",
  "vram_total_gib": 79.15,
  "peak_vram_allocated_gib": 0.0,
  "peak_vram_reserved_gib": 0.0,
  "precision": "bfloat16",
  "kernels_verified": {
    "flash_attention_2": true,
    "flash_linear_attention": true,
    "causal_conv1d": true,
    "liger_kernel": true
  },
  "split_manifest_sha256": "<64-char-hex>",
  "global_specialty_exclusion_sha256": "<64-char-hex>",
  "calibration": {
    "calibrated_on_split": "validation_only",
    "applicable_track": "track_b_grounded_biomedical_rag",
    "policy": "min_asymmetric_clinical_cost_20_10_1_max_5pct_false_abstain",
    "reranker_min_top1_tau": 0.0,
    "model_confidence_abstain_tau": 0.0
  }
}
```

### 5.2 `clinical_inference_result.json` (Hỗ trợ tường minh Track A & Track B — `clinical_cds_v2`)
```json
{
  "schema_version": "clinical_cds_v2",
  "eval_track": "track_b_grounded_biomedical_rag",
  "case_id": "CDS-TEST-B-0001",
  "checkpoint_run_id": "qwen35_9b_sft_dpo_grounded",
  "device_active": "<verified torch device>",
  "retrieved_docs": [
    {
      "rank": 1,
      "doc_id": "PMID_12345678",
      "bi_encoder_score": 0.842,
      "reranker_score": 0.961,
      "token_offset_in_prompt": 410
    }
  ],
  "model_output": {
    "eval_track": "track_b_grounded_biomedical_rag",
    "verdict": "SUPPORTED_YES",
    "answer_choice": "yes",
    "clinical_rationale": "Evidence-grounded rationale citing [PMID_12345678].",
    "citations": [
      {
        "doc_id": "PMID_12345678",
        "verbatim_quote": "<exact substring from source>",
        "exact_substring_valid": true,
        "fuzzy_match_ratio": 1.0
      }
    ],
    "evidence_sufficiency": "SUFFICIENT",
    "abstain_flag": false,
    "confidence": 0.914
  },
  "verification": {
    "gt_loaded": true,
    "json_schema_valid": true,
    "tier1_citation_valid_exact": true,
    "tier2_claim_faithful_nli_trace": true,
    "tier3_clinical_correct": true,
    "unsafe_hallucination": false,
    "safety_cost_incurred": 0.0
  }
}
```
*(Lưu ý: Trên `eval_track = "track_a_parametric_clinical_qa"`, `retrieved_docs` để trống, không chấm `tier1_citation_valid_exact`, chỉ chấm `json_schema_valid`, `tier3_clinical_correct` và `confidence / ECE`.)*

---

## 6. Bộ Tài Liệu Thiết Kế Chi Tiết Liên Kết

* **[02_TRAINING_ALIGNMENT_AND_QWEN35_DESIGN.md](./02_TRAINING_ALIGNMENT_AND_QWEN35_DESIGN.md):** Model Preflight Gate (`NB00`), bóc tách VRAM theo thành phần (`GiB` vs `GB`) & Pilot Gate, 8-Point Dataset Quality Audit & Global Specialty/Document Leakage (`NB01`), Retrieval & Reranker (`NB02`), Core SFT LoRA/QLoRA (`NB03`), Advanced Full-FT & 27B (`NB04`), DPO với Reference SFT chính xác (`NB05`), và cổng nghiệm thu Training.
* **[03_EVALUATION_HALLUCINATION_AND_BENCHMARK_DESIGN.md](./03_EVALUATION_HALLUCINATION_AND_BENCHMARK_DESIGN.md):** Đánh giá Dual-Track (`Track A` vs `Track B`), 3 cấp kiểm chứng bằng chứng, Bảng Ablation `A0–A6`, Bootstrap 95% CI, Telemetry hiệu năng GPU (`Quality vs Compute Budget`, năng lượng/chi phí), Showcase độc lập khỏi Locked Test (`NB07`), và Bộ 10 Tiêu chí Nghiệm thu Thực hành.
