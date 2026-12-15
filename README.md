# Module NLP — Clinical Decision Support & Anti-Hallucination Biomedical RAG (`Spec v2.1`)

> **CLINICAL DECISION SUPPORT RESEARCH PROTOTYPE — NOT A CERTIFIED MEDICAL DEVICE**

Hệ thống thực hành NLP & Alignment quy mô doanh nghiệp trên **NVIDIA A100 PCIe 80 GB (Web Lab)** sử dụng họ mô hình mở **Apache 2.0 thế hệ 2026 (`Qwen3.5-4B / 9B / 27B`, `Qwen3-Embedding-4B`, `Qwen3-Reranker-4B`)**, 5 bộ dữ liệu y sinh mở được chứng thực, kiến trúc **3 cấp độ (`CORE → ADVANCED → RESEARCH`)**, **8 notebooks NLP chuẩn (`NB00 → NB07`)** + nhánh tùy chọn **Track C Multimodal Clinical VLM (`NB08`)** trên chính `Qwen3.5-9B` gốc đa phương thức.

---

## 1. Cấu trúc dự án

```text
Module NLP/
├── docs/                          # 3 tài liệu thiết kế kiến trúc & đánh giá (Spec v2.1)
├── configs/
│   ├── base.yaml                  # Chính sách dùng chung, seed, anti-leakage, rubric 10 hạng mục
│   ├── hardware/                  # profile_a100_80gb.yaml & profile_a100_40gb.yaml
│   └── experiments/               # E0, E1 Retrieval, E1 Scale/Context, E2 DPO, E3 VRAM Wall, E4 VLM (Track C)
├── src/clinical_biomed_nlp/
│   ├── schemas.py                 # Pydantic v2 contracts (CheckpointMeta, Preflight, Track A/B/C)
│   ├── utils/                     # config, reproducibility, hardware + NVML telemetry
│   ├── preflight/                 # 6-Step Live HF Model Preflight & Dynamic Pilot Admission Gate
│   ├── data/                      # 5-dataset download, 8-point quality audit, 3-tier anti-leakage, VLM dHash
│   ├── retrieval/                 # BM25, Qwen3-Embedding-4B + FAISS 171K, Controlled Reranker A6
│   ├── training/                  # Prompts, SFT (BF16 LoRA / QLoRA / 8-bit Full-FT), Exact-Ref DPO, VLM Track C
│   ├── evaluation/                # Dual-Track evaluator, 3-Tier Evidence, McNemar / Paired Bootstrap + Holm-Bonferroni
│   ├── benchmark/                 # Fair FP32/BF16/FA2+FLA+Liger ablation & vLLM HBM2e batched benchmark
│   └── showcase/                  # 5 charts 1080p, Offline HTML (AI-hype lint), 1-click ZIP & 10-point Rubric
├── scripts/                       # CLI runners + setup_weblab.sh + run_full_nlp_pipeline.sh
├── notebooks/                     # NB00 -> NB07 (NLP Core->Research) + NB08 (Optional Track C VLM)
└── tests/                         # Bộ kiểm thử tự động toàn diện (unittest / pytest)
```

---

## 2. Đẩy code lên GitHub & Chạy ngay trên Web Lab A100 80 GB

### Bước A — Đẩy code từ máy local lên GitHub

```bash
cd "d:\Cole\AIE\Module NLP"
git status
git add .
git commit -m "feat(nlp): turnkey Module NLP Spec v2.1 (NB00-NB08 + Live Chat + Track C VLM)"
git push origin main
```

### Bước B — Kéo code về Web Lab A100 PCIe 80 GB & Chạy tự động 1 lệnh

Mở **Terminal** trên JupyterLab (`https://labs.cole.vn/...`):

```bash
git clone https://github.com/tranthaigiabao1708/NLP.git
cd NLP
```

> **Lưu ý nếu ổ đĩa/venv gốc là read-only (`/opt/venv`):** `scripts/setup_weblab.sh` sẽ tự động tạo overlay venv tại `~/nlp_a100_venv` kế thừa nguyên bản CUDA PyTorch của Web Lab và đăng ký kernel Jupyter **`Python (NLP A100 Web Lab)`**.

**Các chế độ chạy 1 lệnh (`scripts/run_full_nlp_pipeline.sh`):**

| Mục tiêu | Lệnh chạy trên Terminal Web Lab |
|---|---|
| **Chạy trọn bộ Level 1 + 2 + 3 (`pilot_and_core`, tự động mở Chatbot khi xong)** | `bash scripts/run_full_nlp_pipeline.sh --tier all --mode pilot_and_core` |
| **Chạy xong tự mở Chatbot ngay trên Terminal (không cần proxy cổng)** | `bash scripts/run_full_nlp_pipeline.sh --tier all --mode pilot_and_core --chat-mode cli` |
| **Chỉ chạy chuẩn tốt nghiệp học viên (Level 1 CORE)** | `bash scripts/run_full_nlp_pipeline.sh --tier core --mode pilot_and_core` |
| **Chạy Level 1 + 2 (SFT + RAG + Reranker A6 + DPO)** | `bash scripts/run_full_nlp_pipeline.sh --tier advanced --mode pilot_and_core` |
| **Chạy full-scale toàn bộ dữ liệu + toàn bộ epoch** | `bash scripts/run_full_nlp_pipeline.sh --tier all --mode full_scale` |
| **Chạy không tự khởi chạy server chat ở cuối (chỉ dùng notebook)** | `bash scripts/run_full_nlp_pipeline.sh --tier all --mode pilot_and_core --no-chat` |
| **Bật thêm nhánh tùy chọn Track C VLM (`NB08`: PathVQA + VQA-RAD)** | `bash scripts/run_full_nlp_pipeline.sh --tier all --mode pilot_and_core --enable-vlm` |

---

## 3. Chạy tương tác từng Notebook trên JupyterLab (`NB00 → NB08`)

Trước tiên chạy `bash scripts/setup_weblab.sh` để đăng ký kernel **`Python (NLP A100 Web Lab)`**, sau đó mở tuần tự trong thư mục `notebooks/`:

| Notebook | Cấp độ | Vai trò kỹ thuật chính |
|---|---|---|
| `NB00_env_and_model_preflight.ipynb` | **Level 1 CORE** | Xác minh GPU thật, `SM80` kernels, **6-Step Model Preflight** (`Qwen3.5-9B/27B`) và **Dynamic Pilot Admission Gate (`2K→16K`)**. |
| `NB01_data_audit_and_anti_leakage.ipynb` | **Level 1 CORE** | Tải 5 bộ dữ liệu y sinh mở, kiểm toán chất lượng 8 bước, tách biệt `Expert / Artificial / Unlabeled`, lọc **Global Zero-Day Specialty**, chia **PubMedQA `300 Val / 200 Showcase / 500 Locked Test`**. |
| `NB02_retrieval_embedding_reranking.ipynb` | **Level 2 ADVANCED** | `BM25` vs `Qwen3-Embedding-4B` + `FAISS 171K`, Train-only Hard Negative Mining và **Controlled Ablation A6 (`Qwen3-Reranker-4B` ON/OFF)** kiểm định bằng **Query-level Paired Bootstrap**. |
| `NB03_llm_sft_lora_and_qlora.ipynb` | **Level 1 CORE** | Huấn luyện **A1 (`Qwen3.5-9B BF16 LoRA`)**, đối chứng **A2 (`4-bit QLoRA`)**, baseline `4B` và **Bài tập nhạy cảm siêu tham số (Rubric #9)**. |
| `NB04_full_ft_and_gpu_optimization.ipynb` | **Level 3 RESEARCH** | **A100 80 GB Showcase**: `Qwen3.5-27B BF16 LoRA` (mỏ neo ưu tiên), `9B Full-FT` có điều kiện (`adamw_bnb_8bit` — chặn cứng FP32 AdamW), `Kernel Ablation` & `vLLM HBM2e`. |
| `NB05_dpo_alignment_and_abstention.ipynb` | **Level 2 ADVANCED** | Tạo cặp DPO có kiểm toán + **50-pair Audit Gate**, **Exact Merged SFT Reference + Step-0 Multi-Metric Logit Parity**, DPO + RPO (`rpo_alpha=0.5`) và **Validation-Only Abstention Gate (`20:10:1`)**. |
| `NB06_evaluation_benchmark_and_error_analysis.ipynb` | **Level 1–3 CORE** | **Duy nhất được mở Locked Test (1 lần chính thức)**: tách **Track A vs Track B**, xác minh bằng chứng **3 tầng**, **Ablation A0–A6 + Holm-Bonferroni (`1K/10K` resamples)** & phân loại lỗi lâm sàng. |
| `NB07_showcase_and_media_kit.ipynb` | **Level 1–3 CORE** | Chạy đối chiếu **duy nhất trên Showcase Pool**, hiển thị **5 biểu đồ `1080p`**, kiểm tra **Rubric 10 hạng mục** và đóng gói **`artifacts/nlp_demo_media_kit.zip`** để tải về máy trước khi tắt Web Lab. |
| `NB08_multimodal_clinical_vlm.ipynb` | **Optional Track C** | *(Tắt mặc định)* Fine-tune chính `Qwen3.5-9B` trên `PathVQA + VQA-RAD` (tùy chọn `PMC-VQA`) với chống trùng ảnh `SHA-256 + dHash`, bẫy `ABSTAIN_INSUFFICIENT_VISUAL_EVIDENCE` & tách biệt hoàn toàn khỏi `A0–A6`. |

---

## 4. Tải Showcase Media Kit trước khi ngừng Web Lab

Sau khi `NB07` hoặc `run_full_nlp_pipeline.sh` hoàn tất, tải ngay tệp duy nhất sau từ JupyterLab về máy cá nhân để bảo toàn toàn bộ kết quả đo thật:
- **`artifacts/nlp_demo_media_kit.zip`** — chứa:
  - 5 biểu đồ kỹ thuật `1920×1080` (`chart_1` → `chart_5`)
  - Trang audit offline **`clinical_audit_showcase.html`** (mở trực tiếp bằng trình duyệt không cần GPU)
  - Báo cáo **`media_kit_summary.json`** kèm trạng thái **10-Category AI Engineer Acceptance Rubric**
  - Bản sao `NB07_showcase_and_media_kit.ipynb`

---

## 5. Ô Chatbot Tự Kiểm Thử Ngay Sau Khi Chạy Xong Trên Web Lab

Sau khi chạy xong `run_full_nlp_pipeline.sh` (hoặc bất kỳ bước huấn luyện `NB03`/`NB05`/`NB08` nào), bạn có ngay **3 cách tự test bằng ô chatbot** (tự động nạp checkpoint tốt nhất vừa huấn luyện và giữ nóng 2 mô hình trên `80 GB VRAM` A100):

1. **Cách 1 — Mở trực tiếp trong JupyterLab (Khuyên dùng cho Cole Web Lab — 100% chạy được, không cần proxy hay mở cổng):**
   - Mở ngay file **`OPEN_CHATBOT_HERE.ipynb`** ở thư mục gốc JupyterLab (hoặc Mục 5 của `notebooks/NB07_showcase_and_media_kit.ipynb`), chọn kernel `Python (NLP A100 Web Lab)` và bấm **Run All**.
   - Hỗ trợ **3 chế độ**: **So sánh Mô hình Gốc vs Sau huấn luyện**, **Tra cứu y văn chống bịa (1-1)**, và **Hỏi đáp tự do nhiều lượt (Free Chat)** bằng **Tiếng Việt** hoặc **Tiếng Anh**, có sẵn 4 nút câu hỏi mẫu 1-click, khung xem tài liệu trích xuất, dán abstract riêng và tải ảnh y khoa (VLM).
2. **Cách 2 — Giao diện Web UI toàn màn hình (tự động khởi chạy ở cuối `run_full_nlp_pipeline.sh`):**
   ```bash
   python scripts/launch_clinical_chat.py --port 8010 --warmup
   ```
   Sau đó mở trình duyệt vào `http://127.0.0.1:8010/` (hoặc URL proxy Web Lab in ngay trên màn hình terminal).
3. **Cách 3 — Chat trực tiếp ngay trên Terminal Web Lab (không cần trình duyệt/cổng):**
   ```bash
   python scripts/launch_clinical_chat.py --cli
   ```

---

## 6. Kiểm thử tự động (Local & Web Lab)

```bash
# Chạy không cần pytest (Windows / Linux local)
python -m unittest discover -s tests -v

# Hoặc chạy bằng pytest trên Web Lab
pytest -v tests/
```
