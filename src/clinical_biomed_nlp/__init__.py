"""Clinical Decision Support & Anti-Hallucination Biomedical RAG x A100 80GB (Module NLP)."""

import os

# Web Lab containers often inject HF_*_OFFLINE=1 by default even when outbound HTTPS is open.
# Allow opting back into strict offline mode via CLINICAL_NLP_FORCE_OFFLINE=1.
if os.environ.get("CLINICAL_NLP_FORCE_OFFLINE") != "1":
    for _hf_var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        if os.environ.get(_hf_var) == "1":
            os.environ[_hf_var] = "0"

__version__ = "0.1.0"
__spec_version__ = "2.1"
