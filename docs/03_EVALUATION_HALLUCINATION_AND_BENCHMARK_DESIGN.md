# 03 — EVALUATION, ABLATION, GPU EFFICIENCY BENCHMARK & ACCEPTANCE RUBRIC (v2.1)

**Parent Architecture:** [01_SYSTEM_ARCHITECTURE_AND_SCENARIO.md](./01_SYSTEM_ARCHITECTURE_AND_SCENARIO.md)  
**Upstream Dependency:** [02_TRAINING_ALIGNMENT_AND_QWEN35_DESIGN.md](./02_TRAINING_ALIGNMENT_AND_QWEN35_DESIGN.md)  
**Key Constraints:** Tách bạch Dual-Track đánh giá (`Track A` vs `Track B`); tách 3 cấp kiểm chứng bằng chứng; bảng Ablation kiểm soát `A0–A6` kèm **ánh xạ đúng Metric → Kiểm định Thống kê + Holm-Bonferroni correction**; tách cứng `Showcase Pool` khỏi `Locked Test`; 10 tiêu chí nghiệm thu thực hành AI Engineer.  
**Status:** Design Specification v2.1 — **Implementation Readiness Review Ready** *(Mọi bảng kết quả chỉ điền sau khi đo thực nghiệm thật trên GPU)*

---

## 1. Hệ Thống Đánh Giá 2 Luồng (Dual-Track) Trên Locked Test (`NB06`)

**Nguyên tắc khóa cứng:** `biomed_locked_test_v1.json` chỉ được mở **1 lần duy nhất** để xuất bảng kết quả chính thức; tuyệt đối không dùng `Locked Test` để tinh chỉnh mô hình hay lặp lại giao diện demo (việc đó dùng riêng `biomed_showcase_pool_v1.json`).

### 1.1 Tách Bạch 2 Luồng Bài Toán (Khắc phục P0 — Không ép `MedQA-USMLE` tìm trong `TREC-COVID`!)

| Luồng Đánh Giá | Tập Dữ Liệu Khóa Cứng | Phạm vi & Quy tắc Công bằng | Bộ Chỉ Số Chính |
|---|---|---|---|
| **Track A — Parametric Clinical QA** *(Suy luận y khoa độc lập, Closed-Book)* | • **`MedQA-USMLE`** (Gold Test độc lập)<br>• **`MedMCQA Known`** (18 chuyên khoa)<br>• **`MedMCQA Zero-Day`** (3 chuyên khoa đã loại xuyên toàn bộ dataset Train/Val) | **Không bắt buộc trích dẫn PMID từ `TREC-COVID`** (vì `TREC-COVID` là kho y văn COVID-19, không phủ các bệnh án nội/nhi/sản/pháp y tổng quát). Kiểm tra năng lực tri thức lâm sàng, tổng quát hóa và hiệu chuẩn xác suất của SFT/Full-FT. | • `USMLE Accuracy` (± 95% Bootstrap CI)<br>• `Known vs Zero-Day Specialty Accuracy`<br>• `Strict JSON Schema Validity (%)`<br>• `ECE (Expected Calibration Error)` |
| **Track B — Evidence-Grounded Biomedical RAG & Anti-Hallucination** *(Open-Book)* | • **`PubMedQA Labeled`** (`500` ca chuyên gia)<br>• **`RAGBench Biomed`** (`pubmedqa`, `covidqa` test)<br>• **`BEIR / TREC-COVID`** (`171,332` bài báo + test qrels)<br>• **`400` ca Abstention Trap** (`250` thiếu + `150` mâu thuẫn bằng chứng) | Mọi kết luận bắt buộc dựa trên văn bản truy hồi thật; kiểm chứng đầy đủ cả tầng Retrieval lẫn **3 cấp độ chất lượng bằng chứng** và **cổng `ABSTAIN`**. | • **Retrieval:** `NDCG@10`, `MRR@10`, `Recall@5/10/20`<br>• **Evidence (3 Cấp tách biệt bên dưới)**<br>• **Abstention:** `Abstention Recall @ ≤5% False Abstention`<br>• **Safety Cost:** $20 \cdot N_{\text{halluc}} + 10 \cdot N_{\text{wrong}} + 1 \cdot N_{\text{false\_abstain}}$ |

### 1.2 Ba Cấp Độ Đánh Giá Bằng Chứng Trên Track B (Tuyệt đối không đánh đồng Citation = No Hallucination!)

Một đoạn trích có thể tồn tại chính xác 100% trong bài báo gốc nhưng **không hề chứng minh** cho kết luận lâm sàng của mô hình! Do đó `NB06` bắt buộc báo cáo riêng rẽ **3 cấp độ**:

| Cấp độ kiểm chứng | Câu hỏi cốt lõi | Phương pháp chấm bắt buộc |
|---|---|---|
| **Cấp 1 — Citation Validity** | Đoạn `verbatim_quote` có thật sự nằm trong đúng `doc_id` được dẫn không? | • **Chỉ số chính:** **`Exact Substring Match`** (sau chuẩn hóa khoảng trắng).<br>• **Chỉ số phụ:** `Fuzzy Match Ratio >= 0.90` (báo cáo tách riêng, không trộn với Exact). |
| **Cấp 2 — Claim Faithfulness** | Kết luận và lập luận (`clinical_rationale`) có thực sự được suy ra từ bằng chứng đã trích dẫn mà không bịa thêm hay không? | • Chấm theo nhãn **`TRACe Faithfulness`** trên `RAGBench` + bộ kiểm định **`NLI Entailment Verifier`** trên `PubMedQA` / `Abstention Trap`.<br>• **Audit độc lập bởi con người (50 mẫu phân tầng):** Xuất `human_eval_audit_50.jsonl` để kiểm định độ đồng thuận (*Cohen's κ*) giữa bộ chấm tự động và người đánh giá! |
| **Cấp 3 — Clinical Correctness** | Đáp án cuối cùng (`verdict` / `answer_choice`) có đúng với nhãn chuyên gia bác sĩ và an toàn theo hàm chi phí `20:10:1` không? | So khớp trực tiếp với nhãn chuyên gia `PubMedQA Labeled` / ground truth và tính `Asymmetric Clinical Safety Cost`. |

---

### 1.3 Bảng Thí Nghiệm Ablation Kiểm Soát (`A0 → A6`) & Chuẩn Kiểm Định Thống Kê (P1)

Mọi phép so sánh giữa `A0–A6` chạy trên **cùng một tập query/case ghép cặp**, áp dụng **Holm-Bonferroni correction** kiểm soát đa kiểm định (*multiple comparisons*), dùng **`1,000` resamples** cho bản chạy nhanh và **`10,000` resamples** cho báo cáo chính thức (tính toán trên CPU, không cam kết cứng thời gian `< 5s`), và tuân thủ **bảng ánh xạ Metric → Kiểm định** bắt buộc sau (**Cấm dùng McNemar cho `NDCG@10`, `MRR`, `Recall@k`!**):

| Loại Metric | Phép Kiểm Định & Khoảng Tin Cậy Bắt Buộc | Đơn vị lấy mẫu Bootstrap |
|---|---|---|
| **Accuracy / Exact Match (nhị phân đúng–sai)** | **McNemar's test** (so sánh paired) + **Paired Bootstrap CI** | Cấp `case / query` |
| **`NDCG@10`, `MRR@10`, `Recall@k` (ranking)** | **Paired Bootstrap** *(tuyệt đối KHÔNG dùng McNemar!)* | **Cấp `query`** *(cấm bootstrap từng document riêng lẻ trong cùng query)* |
| **Citation Validity (nhị phân hợp lệ / tỷ lệ)** | **McNemar** (nhị phân theo case) + **Paired Bootstrap** (tỷ lệ & delta) | Cấp `case / query` |
| **Faithfulness Score & Safety Cost `20:10:1`** | **Paired Bootstrap** (theo phân phối thực nghiệm) | Cấp `case / query` |
| **Latency / Throughput (`ms`, `tok/s`)** | **Paired Bootstrap** hoặc phân tích phân phối đo lặp (`P50/P95/P99`) | Cấp `query / step` |

> **Cảnh báo Công suất Thống kê (`PubMedQA Locked Test`, `N = 500`):** Với `N = 500`, nửa bề rộng khoảng tin cậy 95% nhị thức rơi vào khoảng `±3.8%`. Hệ thống bắt buộc in cảnh báo tự động và **không diễn giải các chênh lệch nhỏ không đạt ý nghĩa sau hiệu chỉnh Holm-Bonferroni** là cải thiện thực sự!

| Mã | Cấu hình Ablation | Thành phần thay đổi | Giữ nguyên | Track A (`USMLE Acc`) | Track B (`PubMedQA F1`) | Cấp 1 Exact Citation | Cấp 2 Faithfulness | Abstain Recall | Safety Cost (`20:10:1` ↓) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **`A0`** | Base LLM Only | Không SFT, không RAG | `Qwen3.5-9B` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **`A1`** | SFT Only (`BF16 LoRA`) | + SFT LoRA | Cùng model/data | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **`A2`** | `QLoRA 4-bit` vs `BF16 LoRA` | Đổi `NF4 QLoRA` | Cùng model/data/steps | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **`A3`** | `SFT + DPO` (No RAG) | + DPO (Exact SFT Ref) | Cùng SFT `A1` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **`A4`** | `RAG + SFT` (No DPO) | + `Qwen3-Embed` + Reranker | Cùng SFT `A1` | N/A *(Track B)* | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **`A5`** | **`RAG + SFT + DPO + ABSTAIN`** | Toàn bộ Level 2 pipeline | Cùng `Qwen3.5-9B` | N/A *(Track B)* | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **`A6`** | `Reranker OFF` vs `ON` (`A5`) | Tắt `Qwen3-Reranker-4B` *(cố định revision/prompt/pool/top-k)* | Cùng Bi-Encoder & LLM | N/A *(Track B)* | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **`L3`** | *Level 3 A100 80 GB Showcase* | `27B BF16 LoRA` *(ưu tiên)* / `9B Full-FT` / `27B DPO` *(Pilot-Gated)* | Cùng pipeline `A5` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

*(Kèm riêng bảng E1a `Context 512 → 16K × Evidence Depth` và bảng `Multi-Seed Stability 3 seeds` cho bài tập nhỏ ở Level 1 / `Qwen3.5-4B`.)*

### 1.4 Module Phân Tích Lỗi Lâm Sàng Tự Động (Automated Error Analysis)
* Xuất tự động **100% ca Ảo giác Nguy hiểm (`Unsafe Hallucination`)**, **100% ca bỏ lọt `Abstention Trap`**, và **Top-15 ca sai Track A (`USMLE`)** kèm phân loại lỗi chuẩn hóa: `FABRICATED_CITATION`, `VALID_QUOTE_UNSUPPORTED_CLAIM` *(trích đúng câu nhưng suy diễn sai!)*, `MISSED_CONTRADICTION`, `CONTEXT_TRUNCATION`, `DOSAGE_OR_NUMERICAL_ERROR`, `OVERCONFIDENT_NO_EVIDENCE`, `ZERODAY_SPECIALTY_GAP`, `JSON_SCHEMA_VIOLATION`.

---

## 2. Benchmark Hiệu Quả Sử Dụng GPU A100 PCIe 80 GB & Chi Phí Năng Lượng (`NB04` & `NB06`)

### 2.1 Bộ 9 Chỉ Số Observability Bắt Buộc Cho Kỹ Sư AI (P1 + P2)

Mọi phiên huấn luyện và benchmark đều thu thập tự động qua `pynvml` (`200 ms`), PyTorch CUDA profiler và MLflow:

| Chỉ số | Đơn vị | Ý nghĩa đào tạo & vận hành thực tế |
|---|---|---|
| **Samples/sec & Tokens/sec** | `samples/s`, `tok/s` | Đo tốc độ xử lý thực của GPU theo kích thước mẫu và độ dài ngữ cảnh. |
| **GPU Utilization** | `%` | Kiểm chứng GPU không bị "đói dữ liệu" (DataLoader / Tokenization bottleneck). |
| **Peak VRAM (`Allocated` & `Reserved`)** | `GiB` (nhị phân) | Bóc tách bộ nhớ tensor thực dùng với bộ nhớ trình cấp phát CUDA giữ lại (phòng OOM do fragmentation). |
| **Training & Validation Loss Curves** | scalar / step | Theo dõi tốc độ hội tụ và phát hiện sớm overfitting. |
| **Gradient Norm** | L2 norm | Phát hiện sớm bất ổn định tối ưu (đặc biệt khi đối chứng `4-bit QLoRA` vs `BF16` trên `Qwen3.5`). |
| **GPU Power & Energy Cost** | `W`, `Wh / kWh`, `USD est.` | Tính năng lượng tiêu thụ thực tế $\int P(t)\,dt$ và ước tính chi phí điện/GPU-hour cho từng thí nghiệm. |
| **Time to Target Metric** | `seconds / minutes` | Thời gian tường thực tế để đạt một mốc chất lượng mục tiêu (ví dụ `Val Loss ≤ X` hoặc `Val Acc ≥ Y`). |
| **Stage Timing Breakdown** | `seconds` theo 7 khâu | Tách bạch `download / audit / index / train / dpo / eval / export` thay vì đưa con số tổng mơ hồ. |

### 2.2 Chứng Minh Giá Trị A100 80 GB Qua 4 Trụ Cột Thực Nghiệm (Bằng Kết Quả Đo Thật)

Thay vì chỉ khoe thông số trên giấy, `NB04` & `NB07` tập trung chứng minh **4 năng lực mà GPU cá nhân không làm được hoặc phải đánh đổi lớn**:
1. **Model Scale:** So sánh trực diện `Qwen3.5-9B LoRA` vs **`Qwen3.5-27B BF16 LoRA`** (cùng dữ liệu, cùng tiêu chí đánh giá).
2. **Fine-Tuning Depth:** Đối chiếu `LoRA` vs **`9B Full-FT`** trên recipe optimizer/offload đã vượt qua Pilot Admission Gate.
3. **Context Length:** Đo chi phí VRAM & chất lượng thực khi tăng ngữ cảnh `2K → 4K → 8K → 16K`.
4. **Training Efficiency:** Báo cáo `Throughput`, `Peak Allocated/Reserved GiB`, `GPU Util`, `Power/Energy`, và **`Time-to-Target Metric`** (`Training Quality vs Compute Budget`).

#### Khung Đối Chiếu Định Hướng *(Phải thay bằng số đo thực tế sau Pilot & Benchmark — không phải kết quả đã xác nhận)*
| Workload | GPU nhỏ (`8–24 GB`) | A100 PCIe 80 GB | Kết quả đo thật (`Peak Reserved GiB / Tok/s / Metric`) |
|---|---|---|---|
| `9B LoRA` *(Student Path)* | Chạy được nếu đủ VRAM | Chạy được mượt ở BF16 | `[TBD — điền sau đo thật]` |
| `9B Full-FT` | Khả năng hạn chế / OOM | Pilot theo cấu hình (`8-bit SR` / `ZeRO-2 offload`; cấm FP32 AdamW thường) | `[TBD — điền sau đo thật]` |
| **`27B LoRA` *(Mỏ neo Showcase 80 GB)*** | Thường không khả thi ở BF16 đầy đủ | Pilot `2K → 4K → 8K → 16K` theo cấu hình | `[TBD — điền sau đo thật]` |
| `16K Context` | Phụ thuộc batch & kiến trúc | Pilot theo cấu hình | `[TBD — điền sau đo thật]` |

### 2.3 Các Trục Benchmark Chi Tiết Trên A100 PCIe 80 GB
1. **Training Speedup & Kernel Ablation:** `CPU-Only` (đủ lõi vật lý, ghi rõ `extrapolated_from_N_steps` nếu ngoại suy) vs A100 PCIe 80 GB (`FP32` → `BF16 SDPA` → `BF16 + FA2 + FLA + Liger-Kernel`).
2. **Pilot OOM Wall Probe (`2K → 4K → 8K → 16K`):** Đo thực nghiệm `peak_allocated_gib` và `peak_reserved_gib` cho `4B LoRA`, `9B LoRA 16K`, **`9B Full-FT`**, **`27B LoRA & DPO`**, `Qwen3-Embedding-4B` (`B32 → B512`), và optional **`35B-A3B` MoE** — vẽ kèm 5 đường trần vật lý tham chiếu (ghi rõ cả `GB` thập phân lẫn `GiB` nhị phân: `8 GB / 7.45 GiB`, `16 GB / 14.9 GiB`, `24 GB / 22.4 GiB`, `40 GB / 37.3 GiB`, `80 GB / 74.5–80 GiB`).
3. **vLLM HBM2e Bandwidth Utilization (`1,935 GB/s`):** Đo `TTFT`, `TPOT`, `total_output_tok/s` ở `batch_size = 1 → 8 → 32 → 64` trên `prompt_len = 4,096`.
4. **Biểu đồ Trọng tâm — `Training Quality vs Compute Budget` (P1):**
   * Trục X: `GPU Compute Time (min)` *(và phiên bản theo `Training Steps`)*.
   * Trục Y: `Validation Loss` / `Validation Clinical Accuracy`.
   * Các đường thực đo 100%: `Base (A0)`, `4-bit QLoRA (A2)`, `BF16 LoRA (A1)`, `9B Full-FT`, `27B BF16 LoRA`.
   * *Thông điệp cốt lõi:* A100 80 GB không chỉ chạy nhanh hơn, mà **mở khóa khả năng chạy các thí nghiệm lớn hơn và đạt chất lượng cao hơn trong cùng một ngân sách thời gian**!

---

## 3. Showcase Độc Lập & Gói Media Kit 1-Click (`NB07`)

* **Tách biệt Showcase khỏi Locked Test:** Mọi màn hình đối chiếu trực quan trong `NB07` và Layer 2 Console chỉ sử dụng **`biomed_showcase_pool_v1.json`** (hoàn toàn không đụng tới `Locked Test`).
* **Gói `artifacts/nlp_demo_media_kit.zip` (tải 1-click trước khi Web Lab ngừng dịch vụ):**
  1. **`chart_1_a100_speedup_and_vllm_hbm2e.png`** (1920×1080) — Training speedup + Kernel Ablation + vLLM `1,935 GB/s` throughput.
  2. **`chart_2_vram_wall_80gb_allocated_vs_reserved.png`** (1920×1080) — Bức tường VRAM 80 GB (hiển thị cả `Allocated` & `Reserved GiB`) với 5 đường trần vật lý.
  3. **`chart_3_quality_vs_compute_budget.png`** (1920×1080) — Biểu đồ **`Training Quality vs Compute Budget`** (`Base / QLoRA / BF16 LoRA / 9B Full-FT / 27B`) + phân tích năng lượng/chi phí.
  4. **`chart_4_ablation_a0_a6_and_context_ladder.png`** (1920×1080) — Tác động tách biệt từng kỹ thuật `A0–A6` kèm thanh lỗi **95% Bootstrap CI** + đường cong `Context 512 → 16K`.
  5. **`chart_5_hallucination_citation_abstention.png`** (1920×1080) — Đối chiếu 3 cấp độ bằng chứng (*Exact Citation / Claim Faithfulness / Clinical Correctness*) và `Safety Cost 20:10:1`.
  6. **Clip MP4 1080p & Báo cáo HTML Tương tác (`clinical_audit_showcase.html`)** minh họa đối chiếu song song 3 tình huống từ `Showcase Pool`: *(1) Điểm mù 512/2K vs 16K*, *(2) Base LLM bịa dẫn chứng vs SFT+DPO tự động `ABSTAIN`*, *(3) Chuyên khoa Zero-Day*.
  7. **Bản sao `NB07_showcase_and_media_kit.ipynb` đã chạy kèm output** + `media_kit_summary.json`.
* **Tùy chọn Layer 2 Console (FastAPI + React):** Giữ nguyên kỷ luật cấm từ ngữ quảng cáo AI (`AI Doctor`, `AI Magic`, `Smart AI`...), bắt buộc hiển thị banner `CLINICAL DECISION SUPPORT RESEARCH PROTOTYPE — NOT A CERTIFIED MEDICAL DEVICE`, và Empty State 0 dữ liệu giả.

---

## 4. Bộ 10 Tiêu Chí Nghiệm Thu Thực Hành AI Engineer (Acceptance Rubric — P0/P1/P2)

Bài thực hành **không nghiệm thu chỉ vì notebook chạy hết không crash**, mà phải xuất trình đủ 10 nhóm bằng chứng sau (kiểm tra tự động bởi `scripts/verify_submission_rubric.py`):

| # | Nhóm nghiệm thu | Bằng chứng bắt buộc để đạt `PASS` |
|---|---|---|
| 1 | **Data Governance** | Có `data_quality_audit.json`, `biomed_split_v1.json`, `global_specialty_exclusion_manifest.json`, tách rõ 3 nhánh `PubMedQA`, và tách `Showcase Pool` khỏi `Locked Test`. |
| 2 | **Real Training Artifacts** | Có trọng số/adapter thật sinh từ huấn luyện kèm `checkpoint_meta.json` và `weights_sha256` khớp tệp trên đĩa. |
| 3 | **Optimization Evidence** | Có log thực tế `train_loss`, `val_loss`, `grad_norm`, `learning_rate` (MLflow + `metrics.jsonl`). |
| 4 | **GPU Telemetry & Cost** | Có log NVML thực tế: `peak_vram_allocated_gib`, `peak_vram_reserved_gib`, `gpu_util`, `power_w`, `energy_wh`, và bảng `Stage Timing Breakdown`. |
| 5 | **Before vs After Fine-Tuning** | Chứng minh định lượng cải thiện từ `A0 (Base)` → `A1 (SFT)` và phân tích `A2 (QLoRA vs BF16 LoRA)`. |
| 6 | **Alignment Proof (Level 2)** | Có báo cáo **Step-0 Logit Parity đa chỉ số** (`max_abs / mean_abs / KL` kèm dtype/backend) PASS, bảng 4 tỷ lệ lỗi của 50 cặp manual audit DPO (`≤ 15%`), và so sánh `SFT-only` vs `SFT+DPO` trên cùng Validation & Locked Test. |
| 7 | **RAG Proof (Level 2)** | Có so sánh `BM25` vs `Qwen3-Embedding-4B`, `A4` vs `A1`, và `A6 (Reranker ON vs OFF)` với revision/prompt/pool/top-k cố định và 0% rò rỉ test qrels. |
| 8 | **Dual-Track Locked Eval & Statistical Rigor** | Báo cáo tách bạch Track A & Track B, tách 3 cấp bằng chứng (`Exact Citation / Faithfulness / Correctness`), áp đúng bảng ánh xạ kiểm định thống kê (**không dùng McNemar cho ranking**) + **Holm-Bonferroni** (`1K` quick / `10K` final) + cảnh báo CI `N=500`, file audit 50 mẫu, và 100% Error Analysis. |
| 9 | **Reproducibility & Student Understanding** | Đầy đủ `config_resolved.yaml`, `seed`, `hf_revision_sha`, `env_freeze.txt`, **VÀ kết quả + giải thích của bài tập học viên tự thay đổi 1 siêu tham số (`LR / Batch / LoRA r`)**. |
| 10 | **Offline-Ready Showcase** | `NB07` chạy bằng checkpoint thật trên `Showcase Pool`, xuất đủ 5 biểu đồ 1080p + HTML/MP4 demo + `artifacts/nlp_demo_media_kit.zip` mở được hoàn toàn offline. |

*(Ghi chú mở rộng **Track C — Optional Multimodal Clinical VLM (`NB08`)**: Khi bật nhánh tùy chọn `e4_multimodal_clinical_vlm.yaml`, báo cáo Track C được tách riêng hoàn toàn khỏi bảng `A0–A6`, dùng `McNemar + Paired Bootstrap` cho closed-ended VQA, `Paired Bootstrap` cấp case cho open-ended F1 và `Visual Abstention Recall @ ≤5% False Abstention`, có `Holm-Bonferroni` và kiểm soát Locked Test Guard giống Track A/B.)*
