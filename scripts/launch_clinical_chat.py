"""Launch Live Clinical RAG & Free Chat Interface after training on Web Lab (Spec v2.1).

Supports 3 modes so you ALWAYS have a working chatbot right after running on Cole Web Lab:
  1. FastAPI Web UI (default):
       python scripts/launch_clinical_chat.py --port 8010 --warmup
       -> Direct local:       http://127.0.0.1:8010/
       -> Cole Web Lab proxy: https://labs.cole.vn/gpu/<gpu-id>/proxy/8010/
  2. Interactive Terminal CLI Chatbot (zero port/browser required):
       python scripts/launch_clinical_chat.py --cli
  3. Native JupyterLab Inline Chatbot (100% guaranteed on Cole Web Lab even if port 8010 is blocked):
       Open `OPEN_CHATBOT_HERE.ipynb` in the repo root and click Run All!
"""

from __future__ import annotations

import argparse
import os
import re
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_biomed_nlp.showcase.chat_web_app import create_chat_app
from clinical_biomed_nlp.showcase.live_chat_engine import LiveClinicalChatEngine
from clinical_biomed_nlp.showcase.media_kit import CLINICAL_DISCLAIMER


def detect_weblab_proxy_url(port: int) -> str:
    """Best-effort detection of Cole Web Lab reverse proxy URL from environment or container hostname."""
    prefix = os.environ.get("JUPYTERHUB_SERVICE_PREFIX", "").strip("/")
    if prefix:
        return f"https://labs.cole.vn/{prefix}/proxy/{port}/"
    gpu_id = os.environ.get("WEB_LAB_GPU_ID", "").strip()
    if not gpu_id:
        host = socket.gethostname()
        # Cole Web Lab containers often have hostnames like 's49' or 'gpu-49'
        m = re.match(r"^(?:s|gpu[-_]?)(\d+)$", host, re.IGNORECASE)
        if m:
            gpu_id = m.group(1)
    if gpu_id:
        return f"https://labs.cole.vn/gpu/{gpu_id}/proxy/{port}/"
    return f"https://labs.cole.vn/gpu/<gpu-id>/proxy/{port}/"


def run_cli_chat(engine: LiveClinicalChatEngine, *, default_mode: str = "side_by_side") -> int:
    """Interactive Vietnamese/English chatbot loop directly inside the Web Lab terminal."""
    mode = default_mode
    lang = "auto"
    st = engine.status()
    print("=" * 78)
    print("CHATBOT KIỂM THỬ MÔ HÌNH NLP — CHẾ ĐỘ TERMINAL (A100 WEB LAB)")
    print(CLINICAL_DISCLAIMER)
    print(f"GPU: {st['device']} ({st['vram_total_gib']} GiB) | Model: {st['active_checkpoint']}")
    print(f"Kho tài liệu tra cứu: {st['corpus_docs_searchable']:,} bài | Chế độ: {mode} | Ngôn ngữ: {lang}")
    print("-" * 78)
    print("Lệnh nhanh:")
    print("  /mode single | side_by_side | free_chat  -> Đổi chế độ trả lời")
    print("  /lang auto | vi | en                     -> Đổi ngôn ngữ trả lời")
    print("  /preset                                  -> Xem và chạy thử câu hỏi mẫu")
    print("  /reset                                   -> Xóa lịch sử hội thoại")
    print("  /quit                                    -> Thoát chatbot")
    print("=" * 78)

    while True:
        try:
            user_in = input(f"\n[{mode}|{lang}] Bạn > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nĐã đóng phiên chatbot.")
            return 0
        if not user_in:
            continue
        if user_in.lower() in ("/quit", "/exit", "exit", "quit"):
            print("Đã đóng phiên chatbot.")
            return 0
        if user_in.startswith("/mode "):
            cand = user_in.split(maxsplit=1)[1].strip()
            if cand in ("single", "side_by_side", "free_chat"):
                mode = cand
                print(f"[OK] Đã chuyển chế độ sang: {mode}")
            else:
                print("[!] Chọn 1 trong 3: single | side_by_side | free_chat")
            continue
        if user_in.startswith("/lang "):
            cand = user_in.split(maxsplit=1)[1].strip()
            if cand in ("auto", "vi", "en"):
                lang = cand
                print(f"[OK] Đã chuyển ngôn ngữ sang: {lang}")
            else:
                print("[!] Chọn 1 trong 3: auto | vi | en")
            continue
        if user_in == "/reset":
            engine.reset_history()
            print("[OK] Đã xóa lịch sử hội thoại.")
            continue
        if user_in == "/preset":
            presets = engine.showcase_presets
            for idx, p in enumerate(presets, start=1):
                print(f"  {idx}. {p['label']}")
            pick = input("Nhập số thứ tự câu hỏi mẫu (hoặc Enter để hủy): ").strip()
            if pick.isdigit() and 1 <= int(pick) <= len(presets):
                chosen = presets[int(pick) - 1]
                print(f"\n>>> Đang chạy mẫu: {chosen['question']}")
                turn = engine.chat_turn(
                    chosen["question"],
                    mode=mode,
                    preset_docs=chosen.get("context_docs"),
                    response_language=lang,
                )
                _print_cli_turn(turn)
            continue

        print("Đang xử lý trên GPU...")
        turn = engine.chat_turn(user_in, mode=mode, response_language=lang)
        _print_cli_turn(turn)


def _print_cli_turn(turn: dict) -> None:
    def _show(label: str, rep: dict | None) -> None:
        if not rep:
            return
        parsed = rep.get("parsed_output") or {}
        verdict = parsed.get("verdict") or parsed.get("answer_choice") or "RAW_OUTPUT"
        rationale = parsed.get("clinical_rationale") or rep.get("raw_text") or ""
        t1 = rep.get("tier1_citation") or {}
        print(f"\n--- {label} ({rep.get('model_label')}) | {rep.get('latency_ms')} ms | Verdict: {verdict} ---")
        if rep.get("abstain_active"):
            print("[TRẠNG THÁI] TỰ TỪ CHỐI AN TOÀN (ABSTAIN SHIELD)")
        elif t1.get("exact_all_valid") is True:
            print("[TRẠNG THÁI] ĐẠT TRÍCH DẪN NGUYÊN VĂN (Tier-1 Exact Quote PASS)")
        print(rationale)
        for c in parsed.get("citations") or []:
            print(f"  * [{c.get('doc_id')}] \"{c.get('verbatim_quote')}\"")

    if turn.get("mode") == "side_by_side":
        _show("MÔ HÌNH GỐC (A0)", turn.get("baseline_reply"))
        _show("MÔ HÌNH SAU HUẤN LUYỆN", turn.get("primary_reply"))
    else:
        _show("TRỢ LÝ NLP", turn.get("primary_reply"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Live Clinical Biomedical RAG & Free Chat UI.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--base-model-id", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--checkpoint", default=None, help="Default checkpoint run_id (auto-selects best if omitted).")
    parser.add_argument("--reranker-model", default="Qwen/Qwen3-Reranker-4B")
    parser.add_argument("--max-corpus-docs", type=int, default=25000)
    parser.add_argument("--cli", action="store_true", help="Run interactive chatbot directly in Terminal (no web server).")
    parser.add_argument("--default-mode", default="side_by_side", choices=["single", "side_by_side", "free_chat"])
    parser.add_argument("--warmup", action="store_true", help="Pre-load the active trained checkpoint onto GPU on startup.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    engine = LiveClinicalChatEngine(
        repo_root=repo_root,
        base_model_id=args.base_model_id,
        default_checkpoint=args.checkpoint,
        reranker_model_id=args.reranker_model,
        max_corpus_docs_bm25=args.max_corpus_docs,
    )

    if args.warmup:
        print(f"Đang nạp sẵn mô hình '{engine.active_checkpoint}' lên GPU để phản hồi nhanh ngay lượt đầu...")
        w = engine.warmup()
        print(f"[OK] Đã nạp xong trong {w['warmup_ms'] / 1000.0:.1f}s (VRAM đang dùng: {w['vram_allocated_gib']} / {w['vram_total_gib']} GiB)")

    if args.cli:
        return run_cli_chat(engine, default_mode=args.default_mode)

    app = create_chat_app(engine)

    import uvicorn  # type: ignore

    st = engine.status()
    proxy_url = detect_weblab_proxy_url(args.port)
    print("=" * 78)
    print("Ô CHATBOT TỰ KIỂM THỬ MÔ HÌNH NLP ĐÃ SẴN SÀNG!")
    print(CLINICAL_DISCLAIMER)
    print(f"GPU: {st['device']} ({st['vram_allocated_gib']}/{st['vram_total_gib']} GiB) | Active Checkpoint: {st['active_checkpoint']}")
    print(f"Kho tài liệu tra cứu: {st['corpus_docs_searchable']:,} bài | Dual-Model Cache: {st['max_cached_models']}")
    print("-" * 78)
    print(f"  [1] Mở Web UI (Local):           http://127.0.0.1:{args.port}/")
    print(f"  [2] Mở Web UI (Web Lab Proxy):   {proxy_url}")
    print("  [3] NẾU WEB LAB CHẶN CỔNG 8010:  Mở ngay file OPEN_CHATBOT_HERE.ipynb ở thư mục gốc")
    print("                                   JupyterLab và bấm Run All (100% chạy trực tiếp, không cần mở cổng)!")
    print("  [4] Hoặc chat ngay trên Terminal: python scripts/launch_clinical_chat.py --cli")
    print("=" * 78)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
