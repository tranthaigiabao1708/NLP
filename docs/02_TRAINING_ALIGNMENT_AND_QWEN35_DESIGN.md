# 02 — TRAINING, ALIGNMENT & QWEN3.5 SYSTEM DESIGN (v2.1 — A100 PCIe 80 GB)

**Parent Architecture:** [01_SYSTEM_ARCHITECTURE_AND_SCENARIO.md](./01_SYSTEM_ARCHITECTURE_AND_SCENARIO.md)  
**Target Hardware:** **NVIDIA A100 PCIe 80 GB** (`80 GB` thập phân ≈ `74.5–80.0 GiB` nhị phân HBM2e, `1,935 GB/s`, `312 TFLOPS BF16`, `SM80`, `300W TDP`) — kèm profile dự phòng `A100 40 GB`  
**Config Bindings:** [`configs/base.yaml`](../configs/base.yaml), [`configs/hardware/profile_a100_80gb.yaml`](../configs/hardware/profile_a100_80gb.yaml), [`configs/experiments/*.yaml`](../configs/experiments/)  
**Status:** Design Specification v2.1 — **Implementation Readiness Review Ready** *(Chờ xác nhận thực nghiệm bằng live Preflight & Pilot trên GPU thật)*

---

## 1. Pre-Flight Hardware Gate & Model Preflight Gate (`NB00`)

### 1.1 Ma trận Nhận diện GPU & Tự động Chọn Hardware Profile

| Biến thể GPU phát hiện qua `nvidia-smi` | VRAM thực tế (`GB` / `GiB`) | Băng thông bộ nhớ | Profile tự động nạp | Level 1–2 (Core + RAG + 9B DPO) | Level 3 (`9B Full-FT`, `27B`, `16K`, `35B-A3B`) |
|---|---:|---:|---|---|---|
| **NVIDIA A100 PCIe 80 GB** *(Mục tiêu chính)* | `80 GB` (`~79.15 GiB`) | **`1,935 GB/s`** | `profile_a100_80gb.yaml` | **BẬT** sau Preflight PASS | **Mở khóa từng cấu hình sau Pilot PASS (`≤ 74.0 GiB` reserved)** |
| **NVIDIA A100 SXM4 80 GB / H100 80 GB** | `80 GB` (`~79.15 GiB`) | `2,039–3,350 GB/s` | `profile_a100_80gb.yaml` | **BẬT** sau Preflight PASS | **Mở khóa sau Pilot PASS** |
| **NVIDIA A100 40 GB** *(Fallback)* | `40 GB` (`~39.5 GiB`) | `1,555 GB/s` | `profile_a100_40gb.yaml` | **BẬT** (`9B` context ≤ 8K) | Tự tắt 80 GB-exclusive workloads (ghi chú minh bạch) |
| **GPU `< 36 GiB` (RTX 4090 / Laptop 8 GB)** | `8–24 GB` | `272–1,008 GB/s` | **WARN / BENCHMARK-ONLY** | Chỉ chạy được phần nhỏ (`4B` / `QLoRA`) | OOM — dùng làm mốc đối chứng phần cứng |

### 1.2 Kiểm tra Phần cứng & Hạ tầng Môi trường (`NB00` — Phần A)
1. **GPU & Driver Verification:** Ghi `name, memory.total, memory.free, driver_version, compute_cap, power.limit` từ `nvidia-smi`; xác nhận `compute_cap >= 8.0`.
2. **Precision & Kernel Stack:** Bật `allow_tf32 = True`, chạy kiểm thử `bfloat16` GEMM, xác minh khả dụng `transformers >= 5.0`, `flash-attn`, `flash-linear-attention`, `causal-conv1d`, `liger-kernel`, `vllm`, `mlflow`.
3. **Storage & Host RAM:** Xác nhận dung lượng ổ đĩa trống `≥ 180 GB`, đo tốc độ đọc NVMe/Parquet (`MB/s`), và ghi nhận `physical_cores` + `ram_total_gib` vào `artifacts/env/weblab_hardware_profile.json`.

### 1.3 Tầng Kiểm Định Model Thực Tế — `MODEL PREFLIGHT GATE` (`NB00` — Phần B, P0 Bắt buộc)

**Nguyên tắc:** Tuyệt đối **không viết code train dựa trên giả định tên module hay kiến trúc trên giấy**, kể cả trong cùng một họ Qwen. Trước khi chạy bất kỳ training run nào, `NB00` thực thi **6 bước kiểm định trực tiếp trên trọng số thật** và lưu kết quả vào `artifacts/env/model_preflight_report.json`:

| Bước Preflight | Nội dung kiểm tra trực tiếp trên model | Điều kiện PASS bắt buộc |
|---|---|---|
| **1. Model Identity** | Truy vấn Hugging Face Hub lấy chính xác `repo_id`, **`revision` commit SHA**, `license`, và `tokenizer` (`pad_token`, `eos_token`, chat template). | Khóa cứng `revision_sha` vào log tái lập; xác nhận license mở. |
| **2. Architecture Inspection** | Đọc `config.json` và duyệt `model.named_modules()` thực tế: `num_hidden_layers`, `hidden_size`, `vocab_size`, tỷ lệ lớp `linear_attn / Gated DeltaNet` vs `full_attn`, tên chính xác các nhánh thị giác (`visual`, `vision_tower`, `merger`), và cờ `thinking_mode`. | Sinh tự động danh sách `verified_exclude_modules` và `verified_lora_targets` từ cây module thật thay vì gõ cứng mù! |
| **3. Precision Validation** | Tải trọng số ở `torch.bfloat16` (và kiểm tra `nf4` cho nhánh đối chứng `A2`), xác nhận không có `NaN/Inf` trên trọng số đầu vào. | Trọng số nạp sạch, đúng `dtype` mục tiêu. |
| **4. Kernel Compatibility** | Xác minh forward thực tế trên kiến trúc model kích hoạt đúng `FA2`, `FLA` (Triton Gated DeltaNet) và `Liger-Kernel` (không tự rơi âm thầm về fallback chậm). | Khẳng định kernel active qua flag & thời gian thực thi. |
| **5. Forward/Backward Smoke Test** | Chạy 2 bước đầy đủ `forward → loss → backward → optimizer.step()` trên batch giả lập ngắn (`bs=1, seq_len=512`), kiểm tra `grad_norm` hữu hạn (`not NaN/Inf`) và trọng số đích thực sự thay đổi. | `loss` hữu hạn, `grad_norm > 0` và không tràn số. |
| **6. Pilot Admission Gate (Động theo Runtime VRAM)** | Đọc `VRAM_usable` (free VRAM thực tế lúc chạy trừ tiến trình hệ thống) và chạy thử 20 bước theo bậc `seq_len = 2K → 4K → 8K → 16K`, đo cả **`peak_vram_allocated_gib`** và **`peak_vram_reserved_gib`** + `sec/step`. | Áp dụng công thức động:<br>$\text{Pilot Pass} \iff (\text{peak\_reserved} \le \text{VRAM}_{\text{usable}} - \text{safety\_margin}) \land \text{no OOM} \land \text{optimizer step succeeds}$<br>*(A100 80 GB sạch: `minimum_free_vram_gib = 72.0`, `safety_margin_gib = 6.0` → trần mục tiêu `~74.0 GiB`)*. **Lưu ý bắt buộc:** Pilot 20 steps chỉ là **Admission Gate**, **không phải cam kết** toàn bộ epoch sẽ hội tụ/ổn định (Full Training Acceptance được chấm riêng bằng loss/grad/val metrics). |

### 1.4 Bóc Tách Toán Học VRAM Theo Từng Thành Phần (Phân biệt `GB` Thập Phân vs `GiB` Nhị Phân)

*Quy đổi chuẩn:* $1\text{ GB} = 10^9\text{ bytes} \approx 0.9313\text{ GiB}$ ($1\text{ GiB} = 2^{30}\text{ bytes}$). Trên thẻ **NVIDIA A100 PCIe 80 GB**, dung lượng vật lý `nvidia-smi` hiển thị khoảng `81,920 MiB` (`80.0 GiB` theo chuẩn HBM2e của NVIDIA; trần an toàn sau CUDA context & allocator fragmentation đặt tại **`74.0 GiB` reserved**).

| Workload (Level 3 — Pilot-Gated) | Model Weights (BF16) | Gradients | Optimizer States | Master Weights | Activations (`Liger` + `FA2/FLA` + Grad Ckpt) | CUDA Context & Fragmentation | **Khả năng trên 1× A100 80 GB** |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Qwen3.5-9B` Full-FT (Standard FP32 AdamW)** | `~16.8 GiB` | `~16.8 GiB` | `~67.1 GiB` *(2×FP32)* | `~33.5 GiB` *(FP32)* | `~6–14 GiB` | `~3–5 GiB` | **KHÔNG KHẢ THI (~145–155 GiB → OOM ngay, CẤM dùng cấu hình này!)** |
| **`Qwen3.5-9B` Full-FT (`AdamW8bit` + BF16 SR)** *(hoặc `ZeRO-2` CPU FP32 Offload khi Host RAM ≥ 128 GiB)* | `~16.8 GiB` | `~16.8 GiB` | `~16.8 GiB` *(8-bit)* hoặc `0 GiB GPU` *(CPU offload)* | `0 GiB GPU` *(BF16 SR hoặc FP32 trên CPU RAM)* | `~6–14 GiB` | `~3–5 GiB` | **Pilot-Gated (`~59–70 GiB` ở 8-bit SR; chỉ bật nếu recipe cụ thể PASS Pilot `2K→4K`!)** |
| **`Qwen3.5-27B` BF16 LoRA SFT (Ưu tiên Mỏ neo Showcase 80 GB)** (`r=64`, `bs=1, 2K→8K`, `AdamW8bit`) | `~50.3 GiB` *(54 GB thập phân)* | `~0.8 GiB` | `~0.8–1.6 GiB` | `~1.6 GiB` | `~6–14 GiB` | `~3–5 GiB` | **Pilot-Gated (`~62–73 GiB`; ưu tiên pilot `2K→4K→8K→16K` làm mỏ neo chứng minh lợi thế 80 GB!)** |
| **`Qwen3.5-27B` BF16 LoRA DPO (Research Showcase)** (`r=32`, `bs=1, 2K→4K`, Precomputed Ref) | `~50.3 GiB` | `~0.4 GiB` | `~0.8 GiB` | `~0.8 GiB` | `~8–14 GiB` | `~3–5 GiB` | **Pilot-Gated riêng cả policy/ref VRAM & thời gian chạy trước khi bật!** |

> **Đảm bảo A100 80 GB Showcase Không Rỗng:** Nếu `9B Full-FT` không vượt qua Pilot Gate với recipe đã chọn, hệ thống bắt buộc giữ lại ít nhất **1 workload phân biệt 80 GB đã PASS Pilot** (ưu tiên **`27B BF16 LoRA`**, hoặc **`Context 16K`**, hoặc **`Contrastive Batch Wall`**) để phần Showcase luôn chứng minh rõ ràng lợi thế 80 GB so với GPU nhỏ.

> **Chính sách Thời gian Chạy (Pilot-Driven Budgeting):** Tài liệu **không cam kết mù** thời gian tổng `45–60 phút` hay `2.5–4 giờ`. Thay vào đó, `NB00` và `NB04` đo và ghi tách bạch 7 thành phần thời gian thực tế: `download_s` | `quality_audit_and_dedup_s` | `corpus_indexing_s` | `training_s` | `dpo_ref_precompute_and_train_s` | `evaluation_s` | `media_kit_export_s`, rồi nội suy chính xác ngân sách bước train phù hợp với thời lượng phiên Web Lab.

---

## 2. Kiểm Toán Chất Lượng Dữ Liệu & Chống Rò Rỉ Đa Tầng (`NB01`)

### 2.1 Kiểm Toán Chất Lượng Tập Dữ Liệu SFT & DPO (8 Hạng mục Bắt buộc — P1)

Trước khi chia tập và huấn luyện, `NB01` chạy tự động bộ kiểm toán 8 điểm và lưu báo cáo vào `artifacts/reports/data_quality_audit.json`:

| # | Kiểm tra chất lượng | Mục đích & Hành động xử lý |
|---|---|---|
| 1 | **Invalid / Incomplete Samples** | Loại 100% mẫu thiếu câu hỏi, thiếu phương án lựa chọn (Track A), hoặc thiếu đáp án chuẩn. |
| 2 | **Empty / Trivial Context** | Phát hiện và loại mẫu Track B có đoạn văn nguồn rỗng hoặc `< 20` tokens. |
| 3 | **Label & Choice Consistency** | Xác minh nhãn (`A/B/C/D` hoặc `yes/no/maybe`) khớp hoàn toàn với bảng lựa chọn hợp lệ. |
| 4 | **Token Length Distribution** | Thống kê `P50 / P90 / P95 / P99 / Max` theo đúng tokenizer `Qwen3.5` để chọn `max_seq_len` có căn cứ. |
| 5 | **Class & Specialty Imbalance** | Báo cáo phân bố nhãn (`yes/no/maybe`, 21 chuyên khoa `MedMCQA`) để phát hiện lệch lớp trước khi train. |
| 6 | **Source Attribution Completeness** | Xác nhận 100% mẫu đều mang metadata `hf_repo`, `split_origin`, `license`, `doc_id`. |
| 7 | **Synthetic vs Expert Origin Tagging** | **Phân tách tuyệt đối 3 nhóm `PubMedQA`:** `pqa_artificial` (`211K`, gắn thẻ `synthetic_heuristic`), `pqa_labeled` (`1K`, gắn thẻ `expert_clinician` — **0% vào Train**), và `pqa_unlabeled` (`61K` — **CẤM TUYỆT ĐỐI đưa vào SFT**, chỉ dùng tùy chọn làm corpus retrieval!). |
| 8 | **Duplicate & Contradictory DPO Pairs** | Loại cặp DPO trùng prompt/response hoặc mâu thuẫn (`chosen` trùng/kém chất lượng hơn `rejected`). |

### 2.2 Chống Rò Rỉ Dữ Liệu Toàn Diện (5 Cơ chế Kiểm Soát — P0)

1. **Lọc trùng 3 tầng (`SHA-256` + `MinHash LSH` Jaccard $\ge 0.85$ + `Qwen3-Embedding-0.6B` Cosine $\ge 0.96$):** Bất kỳ cluster nào xuất hiện trong `Locked Test` hoặc `Showcase Pool` bị xóa hoàn toàn khỏi `Train` và `Val`.
2. **Chống Rò Rỉ Chuyên Khoa Xuyên Tập Dữ Liệu (`global_specialty_exclusion_manifest.json` — P0):**
   * 3 chuyên khoa Zero-Day (`pharmacology`, `psychiatry`, `forensic`) **không chỉ bị loại khỏi `MedMCQA Train/Val`**, mà còn bị lọc bằng **bộ lọc từ khóa MeSH + bộ phân loại chuyên khoa zero-shot/embedding trên TOÀN BỘ `PubMedQA Artificial` và `RAGBench Train/Val`**! Mọi bản ghi bị loại được ghi vết SHA-256 trong `global_specialty_exclusion_manifest.json` để chứng minh tính Zero-Day thực sự.
3. **Chống Rò Rỉ Mức Truy Vấn (`Query Disjointness`):** Khẳng định bất biến `Train_Query ∩ Val_Query ∩ Locked_Test_Query == ∅`.
4. **Chống Rò Rỉ Mức Tài Liệu & PMID (`Document / PMID & Qrels Isolation`):**
   * Kiểm tra trùng `PMID` và semantic overlap trên bằng chứng giữa Train và Test của Track B.
   * **`BeIR/trec-covid` qrels chỉ dành cho đánh giá retrieval:** Tuyệt đối **cấm đưa query/qrels của tập Test vào quá trình Round-2 Hard-Negative Mining hay huấn luyện Bi-Encoder**!
5. **Tách Cứng `Showcase Pool` Khỏi `Locked Test` (Stratified + Guarded):**
   * `PubMedQA Labeled` (`1,000` mẫu chuyên gia) chia **phân tầng (`stratified`) theo đúng tỷ lệ nhãn `yes / no / maybe`**: **`Val_Calib = 300`**, **`Showcase_Pool = 200`**, **`Locked_Test = 500`**, kèm kiểm tra cứng `0` trùng lặp text & `0` trùng lặp `PMID` giữa cả 3 phân vùng!
   * Khóa truy cập cấp code (`block_locked_test_access_in_interactive_ui: true`): giao diện UI và notebook thử nghiệm tuyệt đối không đọc hay hiển thị kết quả `Locked Test`; `biomed_locked_test_v1.json` chỉ mở **1 lần duy nhất** ở `NB06` (và luôn kèm cảnh báo độ rộng CI của `N=500`).

---

## 3. Thiết Kế Huấn Luyện Theo 3 Cấp Độ & 4 Notebook Độc Lập (`NB02 → NB05`)

### 3.1 `NB02` — Biomedical Retrieval, Embedding & Reranking (Level 2 — ADVANCED)
* **Baseline bắt buộc:** `BM25 Okapi` (`k1=1.5, b=0.75`) trên 171,332 bài báo `TREC-COVID`. *(Lưu ý: `BiomedBERT-Large 512` là optional discriminative baseline riêng cho MCQ/Yes-No-Maybe, không bắt buộc trong đường CORE).*
* **Bi-Encoder — `Qwen/Qwen3-Embedding-4B` (Matryoshka `[256, 512, 1024, 2560]`):**
  * Huấn luyện InfoNCE với **Contrastive Batch Wall** (`B32 → B64 → B128` native không GradCache để lộ ngưỡng OOM thật, sau đó `B256 → B512` bằng **`GradCache` chunk=32**).
  * Nhánh Production Hard-Negative chạy `64 queries × (1 pos + 7 hard negs) = 512` mẫu âm/truy vấn bằng `GradCache` — **chỉ mine hard negatives từ tập Train queries** (0% test qrels!).
* **Cross-Encoder Reranker — `Qwen/Qwen3-Reranker-4B` (`pretrained_off_the_shelf`, 32K context):**
  * Dùng trực tiếp bản pretrained cho **Ablation `A6` (Reranker ON vs OFF)** với **5 điều kiện cố định nghiêm ngặt**: đóng băng `hf_revision_sha`, đóng băng `prompt_template_sha256`, dùng chung đúng 1 `candidate_pool` (`Top-50` từ cùng Bi-Encoder), cố định `top-k = 16`, và chấm ON/OFF trên **cùng tập query ghép cặp**; nhánh fine-tune reranker chỉ giữ là cờ `fine_tune_optional: true`.

### 3.2 `NB03` — Core LLM SFT Training: LoRA vs QLoRA & Student Lab (Level 1 — CORE, Bắt buộc)
* **Mục tiêu sư phạm:** Đảm bảo 100% học viên hoàn thành trọn vẹn một chu trình fine-tuning LLM thực chiến, đọc hiểu loss/gradient curves và đánh giá trước–sau.
* **Các run lõi:**
  1. **`A0` Base Baseline:** Đánh giá `Qwen3.5-9B` gốc (chưa SFT) làm mốc chuẩn.
  2. **`qwen35_4b_bf16_lora_core`:** Baseline nhỏ (`Qwen3.5-4B`, `BF16 LoRA r=32`, `4K`).
  3. **`A1` — `qwen35_9b_bf16_lora_core` (Mô hình huấn luyện chính):** `Qwen3.5-9B`, `BF16 LoRA r=64`, `target_modules: "all-linear"` với `exclude_modules` lấy động từ `NB00 Preflight`, `packing=True`, `NEFTune=5.0`.
  4. **`A2` — `qwen35_9b_qlora_4bit_a2` (Đối chứng có kiểm soát):** Giữ **cùng model, cùng data, cùng số steps, cùng seed** nhưng đổi sang `4-bit NF4 QLoRA` để học viên trực tiếp quan sát sự khác biệt về VRAM, tốc độ `tokens/s`, độ ổn định `grad_norm` và chất lượng hội tụ trên khối Hybrid Gated DeltaNet!
* **Bài kiểm tra Thực hành Hiểu Training (Student Hyperparameter Sensitivity Check — Bắt buộc):**
  * Học viên tự chọn và thay đổi **1 siêu tham số** (`lr ∈ {5e-5, 1e-4, 2e-4}`, hoặc `lora_r ∈ {16, 32, 64}`, hoặc `effective_batch_size ∈ {16, 32, 64}`), chạy 1 run ngắn có log MLflow và viết phân tích ngắn giải thích biến động `train_loss / val_loss / grad_norm / VRAM`.

### 3.3 `NB04` — Full Fine-Tuning, Frontier 27B & GPU Optimization (Level 3 — RESEARCH / Pilot-Gated)
Tách hoàn toàn khỏi `NB03` để học viên dễ kiểm soát và debug từng workload nặng trên A100 PCIe 80 GB:
1. **Pilot Gate (`2K → 4K → 8K → 16K`):** Đo `peak_allocated_gib`, `peak_reserved_gib` và `sec/step` trước khi cấp phép chạy.
2. **`Qwen3.5-9B` Full Parameter Fine-Tuning BF16:** Cập nhật 100% trọng số với `AdamW8bit` + `bf16_stochastic_rounding` *(hoặc `ZeRO-2` CPU FP32 master offload khi Host RAM ≥ 128 GB)* + `Liger-Kernel` (`~59–70 GiB` — chứng minh thực tế A100 40 GB OOM!).
3. **`Qwen3.5-27B` Native BF16 LoRA SFT:** Trọng số BF16 chiếm `~50.3 GiB` (không load nổi trên ≤ 40 GB), chạy ở `4K` (lên `8K` nếu Pilot `≤ 74 GiB` reserved).
4. **Context-Length Ladder (`512 → 2K → 4K → 8K → 16K`):** Trên `Qwen3.5-9B` BF16 LoRA gắn với 4 dải độ sâu bằng chứng (`SHALLOW / MEDIUM / DEEP / ULTRA_DEEP`).
5. **Kernel Ablation (`FP32` vs `BF16 SDPA` vs `BF16+FA2+FLA+Liger`), `vLLM` HBM2e (`1,935 GB/s`), và Optional `Qwen3.5-35B-A3B` MoE Probe.**

### 3.4 `NB05` — DPO Alignment & Abstention Gate (Level 2 — ADVANCED, Đã Sửa Lỗi P0 Reference Model!)

#### A. Giao thức Xây dựng & Kiểm toán Tập Cặp DPO (Không mặc định `RAGBench` là cặp có sẵn!)
1. **Xây dựng cặp từ `RAGBench` (`pubmedqa`, `covidqa` — đã qua `global_specialty_exclusion`):**
   * `chosen`: `TRACe faithfulness >= 0.95`, `completeness >= 0.85`, và **vượt qua kiểm tra Exact Substring Citation** trên tài liệu nguồn.
   * `rejected`: `TRACe faithfulness <= 0.50` hoặc có phát biểu không có căn cứ / trích dẫn sai.
2. **Xây dựng 35% Abstention Preference Pairs:** Khi rút bỏ bằng chứng hoặc đưa 2 nghiên cứu mâu thuẫn, `chosen` = JSON chuẩn `ABSTAIN_INSUFFICIENT_EVIDENCE` / `ABSTAIN_CONFLICTING_EVIDENCE`; `rejected` = câu trả lời tự tin vô căn cứ sinh bởi chính SFT checkpoint.
3. **Làm sạch & Cổng Kiểm Toán Thủ Công Ban Đầu (`50` cặp — Initial Quality Gate, KHÔNG mặc định cả tập đã sạch!):**
   * Lọc trùng prompt/pair, loại cặp mâu thuẫn, khóa `len(chosen)/len(rejected) <= 1.5`, và xuất `50` cặp phân tầng ra `artifacts/reports/dpo_preference_manual_audit_50.jsonl`.
   * Bắt buộc ghi nhận đủ **4 tỷ lệ lỗi định lượng**: `label_inversion_rate` (đảo nhãn chosen/rejected), `excessive_length_ratio_rate` (lệch độ dài), `no_substantive_evidence_delta_rate` (không khác biệt thực chất về bằng chứng), và `both_wrong_or_unsupported_rate` (cả hai đều sai/vô căn cứ).
   * **Quy tắc Dừng Lỗi Hệ Thống (`systematic_defect_abort_threshold = 15%`):** Nếu tổng tỷ lệ cặp lỗi vượt ngưỡng hoặc phát hiện lỗi có tính hệ thống → **DỪNG và sửa lại script tạo cặp preference**, tuyệt đối không chỉ xóa tay 50 mẫu đó rồi cho qua!

#### B. Giao thức DPO Reference Model Chính Xác 100% & Kiểm Chứng Tương Đương Logits Đa Chỉ Số (P0)
**Cấm tuyệt đối** việc tắt `A_sft` để lấy reference vì điều đó làm reference rơi về **Base Model** thay vì **SFT Model**! Hệ thống áp dụng đúng 7 bước chuẩn:
1. Hoàn tất SFT và đóng băng SFT checkpoint (`sft_sha256`).
2. **Khởi tạo Reference & Policy từ CÙNG 1 Merged SFT Checkpoint:**
   * *Phương án chính (`merge_sft_then_fresh_dpo_lora`):* Thực hiện `merge_and_unload()` tạo trọng số SFT đóng băng (`merged_sft_sha256`). **Cả `reference` lẫn `policy` (gắn LoRA DPO mới `A_dpo` khởi tạo `B=0`) đều xuất phát từ đúng cùng `merged_sft_sha256` đó!**
   * *Phương án phụ (`dual_adapter_frozen_sft_ref`):* Giữ 2 adapter độc lập (`sft_frozen` đóng băng làm reference, `dpo_policy` copy từ `sft_frozen`).
3. **Kiểm chứng Tương đương Logits Step-0 (Đa chỉ số & Phụ thuộc Precision/Backend — không dùng 1 hằng số cứng mù):**
   * Dùng cùng tokenizer, `input_ids`, `attention_mask`, tắt dropout, đặt `eval()`, chưa cập nhật optimizer.
   * Báo cáo đồng thời **`max_abs_error`**, **`mean_abs_error`**, **`cosine_similarity`** và **`kl_divergence`**, kèm rõ `dtype` và `attention_backend`.
   * Đối chiếu theo ngưỡng đã hiệu chuẩn trong Preflight (ví dụ cùng checkpoint + cùng BF16 backend: mục tiêu `mean_abs_error <= 1e-3`, `max_abs_error <= 1e-2`, `kl_div <= 1e-4`; khác backend/merged-vs-unmerged áp tolerance riêng đã ghi nhận). Nếu vượt ngưỡng → **ABORT ngay lập tức**!
4. **Precompute Reference Log-Probs:** Tính trước toàn bộ `ref_logps` trên tập preference bằng `torch.no_grad()` từ chính SFT checkpoint, lưu cache rồi giải phóng bộ đệm reference khỏi GPU trước khi cập nhật gradient.
5. **Huấn luyện DPO (`beta=0.1, rpo_alpha=0.5, lr=5e-6`, `Liger Fused DPO Loss`)** — mặc định chạy trên **`Qwen3.5-9B` (Level 2)**, và chạy thêm trên **`Qwen3.5-27B` (Level 3 Flagship)** khi Pilot PASS!
6. **Đối chứng bắt buộc trên `Val_Calib`:** So sánh trực tiếp **`SFT-only` vs `SFT+DPO`** trên cùng tập Validation.
7. **Hiệu chuẩn Cổng `ABSTAIN` (chỉ trên Track B Validation):** Tối ưu $(\tau_{\text{rerank}}, \tau_{\text{conf}})$ cực tiểu hóa `SafetyCost = 20*Halluc + 10*Wrong + 1*FalseAbstain` với `False Abstention <= 5%`, đóng băng vào `checkpoint_meta.json`.

---

## 4. Quản Trị Thực Nghiệm (MLflow) & Cổng Nghiệm Thu Training

* **Experiment Registry:** Mọi run trong `NB02–NB05` đều đăng ký tự động vào **MLflow Tracking cục bộ (`artifacts/mlruns`)** ghi đủ: `hf_revision_sha`, `config_resolved.yaml`, `train_loss`, `val_loss`, `grad_norm`, `lr`, `samples/s`, `tokens/s`, `peak_allocated_gib`, `peak_reserved_gib`, `gpu_util`, `power_w`, `energy_wh`.
* **Cổng Nghiệm Thu Training (`Gate T1 – T6`):**
  1. **`T1` (Hardware + Model Preflight PASS):** Có `model_preflight_report.json` với `revision_sha`, cây module thật, smoke backward PASS và Pilot VRAM `allocated/reserved`.
  2. **`T2` (Data Audit & 0% Leakage):** Có `data_quality_audit.json`, `global_specialty_exclusion_manifest.json`, tách sạch 3 nhánh `PubMedQA` và tách riêng `Showcase Pool` khỏi `Locked Test`.
  3. **`T3` (Core SFT & Student Sensitivity):** Hoàn tất `A0 / A1 / A2` trên `Qwen3.5-9B` + 1 bài chạy kiểm chứng độ nhạy siêu tham số của học viên.
  4. **`T4` (Retrieval & A6 Reranker — Level 2):** `Qwen3-Embedding-4B` vượt `BM25` trên tập Val (0% test qrels trong mining) và chạy được Ablation `A6` với `Qwen3-Reranker-4B` pretrained.
  5. **`T5` (Exact SFT-Ref DPO & Manual Audit — Level 2):** Pass `step0_logit_equivalence`, có file kiểm duyệt 50 cặp DPO và bằng chứng `SFT+DPO` cải thiện `Val SafetyCost` so với `SFT-only`.
  6. **`T6` (Pilot Admission Gate & Full Training Acceptance tách bạch — Level 3):** Mọi workload `9B Full-FT`, `27B`, `16K` đều phải vượt **Pilot Admission Gate động** (`peak_reserved <= VRAM_usable - safety_margin`), **VÀ** đạt **Full Training Acceptance** (loss hội tụ, grad_norm ổn định, không NaN). Đảm bảo Showcase có ít nhất 1 workload phân biệt 80 GB đã PASS hoàn chỉnh!

---

## 5. Nhánh Mở Rộng Tùy Chọn — Track C: Multimodal Clinical VLM (`NB08`, Tách Biệt Khỏi `NB00–NB07`)

* **Cấu hình điều khiển:** [`configs/experiments/e4_multimodal_clinical_vlm.yaml`](../configs/experiments/e4_multimodal_clinical_vlm.yaml) (`enabled_by_default: false` — bật độc lập không làm thay đổi bất kỳ kết quả nào của Track A/B hay Ablation `A0–A6`).
* **Kiến trúc:** Tận dụng chính bản chất early-fusion VLM của **`Qwen/Qwen3.5-9B`** — chỉ riêng trong `NB08` mới đặt `freeze_vision_tower = false` để gắn LoRA (`r=32`, `BF16`, `AdamW8bit`) lên cả nhánh `visual/merger` và nhánh `language`.
* **Dữ liệu mở & Chống rò rỉ ảnh:** **`flaviagiammarino/path-vqa`** (`MIT`, ~32.6K tiêu bản giải phẫu bệnh) + **`flaviagiammarino/vqa-rad`** (`CC0-1.0`, ~2.2K X-quang/CT/MRI) *(tùy chọn mở rộng `xmcmic/PMC-VQA`, ~227K)*. Áp dụng lọc trùng ảnh 2 tầng (**Exact Image `SHA-256`** + **64-bit Perceptual `dHash` Hamming ≤ 4**) và tách riêng `vlm_showcase_pool_v1.json` khỏi `vlm_locked_test_v1.json`.
* **2 Thí nghiệm VLM:** (1) **Visual Resolution & Adaptation (`V1_low_res → V2_mid_res → V3_high_res` Pilot-Gated)** đối chứng Zero-Shot vs Fine-tuned VLM; (2) **Visual Hallucination & Abstention Trap (`200` ca)** ghép sai ảnh hoặc hỏi thông số xét nghiệm không có trên phim chụp → kiểm chứng nhãn **`ABSTAIN_INSUFFICIENT_VISUAL_EVIDENCE`**.
