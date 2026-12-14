#!/usr/bin/env bash
# Web Lab Direct Environment Setup for Module NLP (Linux / Ubuntu + NVIDIA A100 PCIe 80 GB + JupyterLab)
# Handles read-only /opt/venv via user-writable overlay venv (~/nlp_a100_venv) inheriting CUDA PyTorch.
set -euo pipefail

echo "=== [1/6] Verifying NVIDIA GPU via nvidia-smi ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found on Web Lab host." >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,compute_cap,power.limit --format=csv

echo "=== [2/6] Preparing writable Python environment (overlay ~/nlp_a100_venv if base site is read-only) ==="
BASE_SITE=$(python3 -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
PY_VER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")

if [ -w "${BASE_SITE}" ]; then
  echo "Base site-packages (${BASE_SITE}) is writable; using active Python directly."
  PY_BIN="$(command -v python3)"
else
  VENV_DIR="${HOME}/nlp_a100_venv"
  echo "Base site-packages (${BASE_SITE}) is read-only; creating overlay venv at ${VENV_DIR}..."
  if [ ! -d "${VENV_DIR}" ]; then
    python3 -m venv "${VENV_DIR}"
  fi
  OVERLAY_SITE="${VENV_DIR}/lib/python${PY_VER}/site-packages"
  echo "${BASE_SITE}" > "${OVERLAY_SITE}/weblab_base_venv.pth"
  # shellcheck disable=SC1090
  source "${VENV_DIR}/bin/activate"
  PY_BIN="${VENV_DIR}/bin/python"
fi

echo "=== [3/6] Checking PyTorch CUDA & installing core NLP dependencies ==="
TORCH_OK=$("${PY_BIN}" -c "import torch; print('1' if torch.cuda.is_available() else '0')" 2>/dev/null || echo "0")
if [ "${TORCH_OK}" != "1" ]; then
  echo "CUDA PyTorch not detected; installing PyTorch cu124/cu128..."
  "${PY_BIN}" -m pip install --upgrade pip
  "${PY_BIN}" -m pip install torch torchvision
else
  "${PY_BIN}" -c "import torch; print('Using inherited PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'GPU:', torch.cuda.get_device_name(0))"
fi

# Core libraries (never downgrade inherited torch)
"${PY_BIN}" -m pip install -q \
  "pydantic>=2.7" PyYAML numpy pandas pyarrow tqdm psutil nvidia-ml-py \
  scikit-learn scipy matplotlib pillow rank-bm25 mlflow nbformat ipykernel ipywidgets pytest \
  fastapi "uvicorn[standard]" python-multipart httpx safetensors sentencepiece

# Latest transformers v5+ & matching HF training stack (upgrade peft/trl/accelerate together so peft matches transformers v5!)
"${PY_BIN}" -m pip install -q --upgrade \
  "transformers>=5.0.0" "peft>=0.18.0" "trl>=0.24.0" "accelerate>=1.11.0" \
  "datasets>=3.0.0" "huggingface-hub>=0.28.0" "bitsandbytes>=0.45.0" || \
  "${PY_BIN}" -m pip install -q --upgrade "git+https://github.com/huggingface/transformers.git@main" peft trl accelerate

"${PY_BIN}" -m pip install -q -e . --no-deps

echo "=== [4/6] Installing A100 SM80 high-speed kernels (prebuilt wheels only to avoid slow source builds) ==="
"${PY_BIN}" -m pip install -q liger-kernel || echo "WARN: liger-kernel install skipped."
"${PY_BIN}" -m pip install -q --only-binary=:all: causal-conv1d || echo "WARN: causal-conv1d prebuilt wheel unavailable (PyTorch fallback active)."
"${PY_BIN}" -m pip install -q flash-linear-attention || echo "WARN: flash-linear-attention install skipped."
"${PY_BIN}" -m pip install -q --only-binary=:all: flash-attn || echo "WARN: flash-attn prebuilt wheel unavailable (PyTorch A100 SDPA FlashAttention active)."
"${PY_BIN}" -m pip install -q --only-binary=:all: vllm || echo "WARN: vllm prebuilt wheel unavailable (HF batched fallback active)."
"${PY_BIN}" -m pip install -q faiss-gpu-cu12 || "${PY_BIN}" -m pip install -q faiss-cpu || echo "WARN: faiss skipped."

echo "=== [5/6] Registering JupyterLab kernel 'Python (NLP A100 Web Lab)' ==="
"${PY_BIN}" -m ipykernel install --user --name nlp-a100-weblab --display-name "Python (NLP A100 Web Lab)"

echo "=== [6/6] Running Phase-1 Hardware Gate (scripts/verify_env_and_preflight.py --hardware-only) ==="
"${PY_BIN}" scripts/verify_env_and_preflight.py --hardware-only

echo ""
echo "=== Module NLP A100 Web Lab setup complete! ==="
echo "In terminal, activate with: source ~/nlp_a100_venv/bin/activate"
echo "In JupyterLab, select kernel: Python (NLP A100 Web Lab)"
echo "Next step: Run NB00_env_and_model_preflight.ipynb (with real model preflight & pilot) and NB01_data_audit_and_anti_leakage.ipynb"
