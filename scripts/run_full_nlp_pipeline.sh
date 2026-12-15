#!/usr/bin/env bash
# Turnkey Web Lab A100 PCIe 80 GB Execution Pipeline for Module NLP (Spec v2.1)
# Usage:
#   bash scripts/run_full_nlp_pipeline.sh [--tier core|advanced|research|all] [--mode pilot_and_core|full_scale] [--enable-vlm] [--chat-mode web|cli|notebook|none] [--chat-port 8010] [--no-chat]
set -euo pipefail

TIER="all"
MODE="pilot_and_core"
ENABLE_VLM="0"
CHAT_MODE="web"
CHAT_PORT="8010"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tier) TIER="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --enable-vlm) ENABLE_VLM="1"; shift ;;
    --chat-mode) CHAT_MODE="$2"; shift 2 ;;
    --chat-port) CHAT_PORT="$2"; shift 2 ;;
    --no-chat) CHAT_MODE="none"; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
export HF_DATASETS_OFFLINE=0

echo "=== [NB00] Setup Environment, Hardware Gate & 6-Step Model Preflight (Tier=${TIER}, Mode=${MODE}) ==="
bash scripts/setup_weblab.sh
if [ -f "${HOME}/nlp_a100_venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "${HOME}/nlp_a100_venv/bin/activate"
fi

if [ ! -f "artifacts/env/model_preflight_report.json" ]; then
  if [[ "${TIER}" == "research" || "${TIER}" == "all" ]]; then
    python scripts/verify_env_and_preflight.py --models Qwen/Qwen3.5-9B Qwen/Qwen3.5-27B --run-pilot --pilot-seq-lens 2048 4096 8192
  else
    python scripts/verify_env_and_preflight.py --models Qwen/Qwen3.5-9B --run-pilot --pilot-seq-lens 2048 4096
  fi
fi

echo "=== [NB01] Download 5 Biomedical Datasets, 8-Point Quality Audit & Anti-Leakage Splits ==="
if [ ! -f "artifacts/manifests/biomed_split_v1.json" ]; then
  python scripts/download_and_audit_data.py --mode "${MODE}"
fi

if [[ "${TIER}" == "advanced" || "${TIER}" == "all" ]]; then
  echo "=== [NB02] Biomedical Retrieval (BM25 vs Qwen3-Embedding-4B + Pretrained Reranker A6) ==="
  if [ ! -f "artifacts/reports/retrieval_eval_a6.json" ]; then
    python scripts/train_retrieval.py
  fi
fi

echo "=== [NB03] Level 1 CORE SFT (Qwen3.5-9B BF16 LoRA A1 + 4-bit QLoRA A2 Comparator + 4B Baseline) ==="
STEPS_FLAG=""
if [[ "${MODE}" == "pilot_and_core" ]]; then
  STEPS_FLAG="--max-steps 250"
fi
if [ ! -f "artifacts/checkpoints/qwen35_4b_bf16_lora_core/checkpoint_meta.json" ]; then
  python scripts/train_sft.py --run-id qwen35_4b_bf16_lora_core --model-id Qwen/Qwen3.5-4B --tier level1_core --method bf16_lora --lora-r 32 --lora-alpha 64 --batch-size 8 --grad-accum 4 ${STEPS_FLAG}
fi
if [ ! -f "artifacts/checkpoints/qwen35_9b_bf16_lora_core/checkpoint_meta.json" ]; then
  python scripts/train_sft.py --run-id qwen35_9b_bf16_lora_core --model-id Qwen/Qwen3.5-9B --tier level1_core --method bf16_lora --lora-r 64 --lora-alpha 128 --batch-size 4 --grad-accum 8 ${STEPS_FLAG}
fi
if [ ! -f "artifacts/checkpoints/qwen35_9b_qlora_4bit_a2/checkpoint_meta.json" ]; then
  python scripts/train_sft.py --run-id qwen35_9b_qlora_4bit_a2 --model-id Qwen/Qwen3.5-9B --tier level1_core --method qlora_nf4 --lora-r 64 --lora-alpha 128 --batch-size 4 --grad-accum 8 ${STEPS_FLAG}
fi

if [[ "${TIER}" == "research" || "${TIER}" == "all" ]]; then
  echo "=== [NB04] Level 3 RESEARCH (Pilot-Gated 27B LoRA Anchor, 9B Full-FT & Fair Benchmarks) ==="
  if [ ! -f "artifacts/checkpoints/qwen35_27b_bf16_lora_sft/checkpoint_meta.json" ]; then
    python scripts/train_sft.py --run-id qwen35_27b_bf16_lora_sft --model-id Qwen/Qwen3.5-27B --tier level3_research --method bf16_lora --lora-r 64 --lora-alpha 128 --batch-size 1 --grad-accum 32 --max-seq-len 4096 ${STEPS_FLAG} || echo "WARN: 27B LoRA skipped (check pilot VRAM report)."
  fi
  if [ ! -f "artifacts/checkpoints/qwen35_9b_full_ft_bf16/checkpoint_meta.json" ]; then
    python scripts/train_sft.py --run-id qwen35_9b_full_ft_bf16 --model-id Qwen/Qwen3.5-9B --tier level3_research --method full_parameter_bf16 --optimizer adamw_bnb_8bit --lr 1.5e-5 --batch-size 1 --grad-accum 32 --max-seq-len 4096 ${STEPS_FLAG} || echo "WARN: 9B Full-FT skipped (check pilot VRAM report)."
  fi
  if [ ! -f "artifacts/reports/benchmark_a100_80gb.json" ]; then
    python scripts/run_benchmarks.py --device cuda --run-vllm --output artifacts/reports/benchmark_a100_80gb.json
  fi
  if [ ! -f "artifacts/reports/benchmark_cpu_only.json" ]; then
    python scripts/run_benchmarks.py --device cpu --seq-len 512 --warmup 1 --steps 2 --output artifacts/reports/benchmark_cpu_only.json
  fi
fi

if [[ "${TIER}" == "advanced" || "${TIER}" == "all" ]]; then
  echo "=== [NB05] Level 2 ADVANCED (Audited DPO with Exact Frozen SFT Ref & Step-0 Parity) ==="
  if [ ! -f "artifacts/checkpoints/qwen35_9b_sft_dpo_grounded/checkpoint_meta.json" ]; then
    python scripts/train_dpo.py --run-id qwen35_9b_sft_dpo_grounded --sft-dir artifacts/checkpoints/qwen35_9b_bf16_lora_core --base-model-id Qwen/Qwen3.5-9B --tier level2_advanced ${STEPS_FLAG}
  fi
fi

echo "=== [NB06] Single-Pass Dual-Track Locked Test Evaluation (A0 -> A5 / Level 3) ==="
if [ ! -f "artifacts/reports/locked_test_eval/a0_base_qwen35_9b/eval_locked_test.json" ]; then
  python scripts/evaluate_locked_test.py --run-id a0_base_qwen35_9b --base-model-id Qwen/Qwen3.5-9B
fi
for RUN in qwen35_9b_bf16_lora_core qwen35_9b_qlora_4bit_a2 qwen35_9b_sft_dpo_grounded qwen35_27b_bf16_lora_sft qwen35_9b_full_ft_bf16; do
  if [ -d "artifacts/checkpoints/${RUN}/final_model" ] && [ ! -f "artifacts/reports/locked_test_eval/${RUN}/eval_locked_test.json" ]; then
    BASE_ID="Qwen/Qwen3.5-9B"
    if [[ "${RUN}" == *"27b"* ]]; then BASE_ID="Qwen/Qwen3.5-27B"; fi
    python scripts/evaluate_locked_test.py --run-id "${RUN}" --base-model-id "${BASE_ID}" --checkpoint-dir "artifacts/checkpoints/${RUN}"
  fi
done
echo "=== [NB06 AGGREGATE] Computing Ablation A0-A6 Paired McNemar / Paired Bootstrap + Holm-Bonferroni ==="
python scripts/evaluate_locked_test.py --aggregate-all --baseline-run-id a0_base_qwen35_9b

if [[ "${ENABLE_VLM}" == "1" ]]; then
  echo "=== [NB08 OPTIONAL TRACK C] Multimodal Clinical VLM (PathVQA + VQA-RAD on Qwen3.5-9B) ==="
  if [ ! -f "artifacts/manifests/biomed_vlm_track_c_v1.json" ]; then
    python scripts/download_and_audit_vlm.py
  fi
  if [ ! -f "artifacts/checkpoints/qwen35_9b_vlm_track_c/checkpoint_meta.json" ]; then
    python scripts/train_vlm_track_c.py
  fi
fi

echo "=== [NB07] Build 5 Charts, Showcase Pool HTML, 1-Click ZIP & 10-Category Rubric ==="
python scripts/build_demo_media_kit.py

echo ""
echo "=============================================================================="
echo "  MODULE NLP PIPELINE COMPLETE — Ô CHATBOT TỰ KIỂM THỬ ĐÃ SẴN SÀNG!"
echo "=============================================================================="
ls -lh artifacts/media_kit/ artifacts/nlp_demo_media_kit.zip || true
echo ""
echo "3 CÁCH MỞ Ô CHATBOT TỰ TEST NGAY TRÊN COLE WEB LAB:"
echo "  [1] KHUYÊN DÙNG (100% chạy được trong JupyterLab, không cần mở cổng):"
echo "      Mở file OPEN_CHATBOT_HERE.ipynb ngay ở thư mục gốc -> bấm Run All!"
echo "  [2] Giao diện Web UI toàn màn hình (cổng ${CHAT_PORT}):"
echo "      python scripts/launch_clinical_chat.py --port ${CHAT_PORT} --warmup"
echo "  [3] Chat trực tiếp ngay trên Terminal (không cần trình duyệt):"
echo "      python scripts/launch_clinical_chat.py --cli"
echo "=============================================================================="

if [[ "${CHAT_MODE}" == "web" ]]; then
  echo ""
  echo "Đang tự động khởi chạy Web UI Chatbot ở cổng ${CHAT_PORT} (Nhấn Ctrl+C để dừng; hoặc mở OPEN_CHATBOT_HERE.ipynb trong JupyterLab)..."
  python scripts/launch_clinical_chat.py --port "${CHAT_PORT}" --warmup
elif [[ "${CHAT_MODE}" == "cli" ]]; then
  echo ""
  echo "Đang tự động mở Ô Chatbot trực tiếp ngay trên Terminal..."
  python scripts/launch_clinical_chat.py --cli --warmup
else
  echo "Chế độ --chat-mode=${CHAT_MODE}: hãy mở OPEN_CHATBOT_HERE.ipynb trong JupyterLab để bắt đầu tự test!"
fi
