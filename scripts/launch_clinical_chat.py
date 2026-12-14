"""Launch Standalone FastAPI Live Clinical RAG & VLM Chat Web UI (Spec v2.1).

Usage on Web Lab Terminal:
  python scripts/launch_clinical_chat.py --port 8010

Then open in browser:
  - Direct local:       http://127.0.0.1:8010/
  - Cole Web Lab proxy: https://labs.cole.vn/gpu/<your-gpu-id>/proxy/8010/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_biomed_nlp.showcase.chat_web_app import create_chat_app
from clinical_biomed_nlp.showcase.live_chat_engine import LiveClinicalChatEngine
from clinical_biomed_nlp.showcase.media_kit import CLINICAL_DISCLAIMER


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Live Clinical Biomedical RAG & VLM Audit Chat Web UI.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--base-model-id", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--checkpoint", default=None, help="Default checkpoint run_id (auto-selects best if omitted).")
    parser.add_argument("--reranker-model", default="Qwen/Qwen3-Reranker-4B")
    parser.add_argument("--max-corpus-docs", type=int, default=25000)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    engine = LiveClinicalChatEngine(
        repo_root=repo_root,
        base_model_id=args.base_model_id,
        default_checkpoint=args.checkpoint,
        reranker_model_id=args.reranker_model,
        max_corpus_docs_bm25=args.max_corpus_docs,
    )
    app = create_chat_app(engine)

    import uvicorn  # type: ignore

    st = engine.status()
    print("=" * 78)
    print(CLINICAL_DISCLAIMER)
    print(f"Device: {st['device']} | Active Checkpoint: {st['active_checkpoint']}")
    print(f"Searchable Biomedical Abstracts: {st['corpus_docs_searchable']:,}")
    print(f"Direct URL:        http://127.0.0.1:{args.port}/")
    print(f"Web Lab Proxy URL: https://labs.cole.vn/gpu/<id>/proxy/{args.port}/")
    print("=" * 78)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
