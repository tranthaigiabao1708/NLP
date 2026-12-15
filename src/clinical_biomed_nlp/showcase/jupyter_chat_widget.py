"""Native JupyterLab Inline Live Clinical RAG & VLM Chatbot Widget (ipywidgets).

Works 100% directly inside Cole Web Lab JupyterLab (OPEN_CHATBOT_HERE.ipynb & NB07)
with ZERO extra ports, reverse-proxy setup, or firewall changes required!
"""

from __future__ import annotations

import html
import tempfile
from pathlib import Path
from typing import Any

from clinical_biomed_nlp.showcase.live_chat_engine import LiveClinicalChatEngine
from clinical_biomed_nlp.showcase.media_kit import CLINICAL_DISCLAIMER

_VERDICT_LABELS_VI: dict[str, str] = {
    "SUPPORTED": "Được bằng chứng hỗ trợ (SUPPORTED)",
    "SUPPORTED_YES": "Được bằng chứng hỗ trợ (SUPPORTED_YES)",
    "REFUTED": "Bị bằng chứng bác bỏ (REFUTED)",
    "ABSTAIN_INSUFFICIENT_EVIDENCE": "Từ chối kết luận — thiếu bằng chứng",
    "ABSTAIN_CONFLICTING_EVIDENCE": "Từ chối kết luận — dữ liệu trái chiều",
    "ABSTAIN_INSUFFICIENT_VISUAL_EVIDENCE": "Từ chối kết luận — hình ảnh không đủ dữ liệu",
    "FREE_CHAT": "Hỏi đáp tự do (Free Chat)",
    "RAW_OUTPUT": "Lỗi định dạng — hiển thị dữ liệu thô (RAW_OUTPUT)",
}


def format_turn_html(turn: dict[str, Any]) -> str:
    """Render one completed chat turn into clean modern chat bubbles for JupyterLab Output."""

    def _card(rep: dict[str, Any] | None, title: str, border_color: str) -> str:
        if not rep:
            return ""
        parsed = rep.get("parsed_output") or {}
        abstain = bool(rep.get("abstain_active"))
        t1 = rep.get("tier1_citation") or {}
        t2 = rep.get("tier2_faithfulness") or {}
        is_free = turn.get("mode") == "free_chat" and not turn.get("has_image")

        lat_s = float(rep.get("latency_ms") or 0.0) / 1000.0
        badges = [
            f"<span style='background:#161f2e;color:#79c0ff;padding:2px 8px;border-radius:10px;font-size:11px;'>"
            f"{lat_s:.1f}s ({rep.get('latency_ms')} ms)</span>"
        ]
        if is_free:
            badges.append(
                "<span style='background:#161f2e;color:#93c5fd;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:700;'>"
                "Hỏi đáp tự do</span>"
            )
        else:
            if rep.get("json_schema_valid"):
                badges.append(
                    "<span style='background:#12261e;color:#56d364;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:700;'>"
                    "Đúng định dạng</span>"
                )
            else:
                badges.append(
                    "<span style='background:#2d1618;color:#ff7b72;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:700;'>"
                    "Lỗi định dạng</span>"
                )
            if abstain:
                badges.append(
                    "<span style='background:#271c3a;color:#d2a8ff;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:700;'>"
                    "Tự từ chối an toàn · ABSTAIN SHIELD</span>"
                )
            elif t1.get("exact_all_valid") is True:
                badges.append(
                    "<span style='background:#12261e;color:#56d364;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:700;'>"
                    "Đạt trích dẫn nguyên văn · Tier-1 Exact Quote PASS</span>"
                )
            elif t1.get("exact_all_valid") is False:
                badges.append(
                    "<span style='background:#2d1618;color:#ff7b72;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:700;'>"
                    "Chưa xác minh trích dẫn · Tier-1 Citation UNVERIFIED</span>"
                )

            if not abstain and t2.get("faithful") is True:
                badges.append(
                    "<span style='background:#12261e;color:#56d364;padding:2px 8px;border-radius:10px;font-size:11px;'>"
                    "Bám sát tài liệu · Tier-2 Faithful</span>"
                )
            elif not abstain and t2.get("faithful") is False:
                badges.append(
                    "<span style='background:#2d1618;color:#ff7b72;padding:2px 8px;border-radius:10px;font-size:11px;'>"
                    "Chưa đủ bám sát · Tier-2 Unsupported</span>"
                )

        raw_verdict = str(parsed.get("verdict") or parsed.get("answer_choice") or "RAW_OUTPUT")
        verdict_vi = _VERDICT_LABELS_VI.get(raw_verdict, raw_verdict)
        rationale = str(parsed.get("clinical_rationale") or rep.get("raw_text") or "")
        rationale_html = html.escape(rationale).replace("\n", "<br/>")

        cites_html = "".join(
            f"<div style='background:#161b22;border-left:3px solid #2f81f7;padding:6px 10px;margin-top:6px;font-size:12px;border-radius:4px;'>"
            f"<b>[{html.escape(str(c.get('doc_id')))}]</b> &ldquo;{html.escape(str(c.get('verbatim_quote')))}&rdquo;</div>"
            for c in (parsed.get("citations") or [])
        )
        gate_html = ""
        if rep.get("abstention_gate_triggered"):
            gate_html = (
                f"<div style='background:#2b2111;border-left:3px solid #d29922;padding:6px 10px;margin-top:6px;"
                f"font-size:12px;color:#f2cc60;border-radius:4px;'>"
                f"<b>Cổng kiểm soát tự động kích hoạt:</b> {html.escape(str(rep.get('abstention_gate_reason')))}</div>"
            )
        raw_details = ""
        if not is_free:
            raw_details = (
                f"<details style='margin-top:8px;font-size:11.5px;color:#8b949e;'>"
                f"<summary style='cursor:pointer;'>Xem dữ liệu gốc (Raw JSON / Output)</summary>"
                f"<pre style='background:#090c10;padding:8px;border-radius:6px;white-space:pre-wrap;color:#c9d1d9;margin-top:4px;'>"
                f"{html.escape(str(rep.get('raw_text') or ''))}</pre></details>"
            )

        col = "#8957e5" if abstain else border_color
        return (
            f"<div style='flex:1;min-width:0;background:#0d1117;border:1px solid #30363d;border-left:4px solid {col};border-radius:10px;padding:12px;'>"
            f"<div style='font-weight:700;font-size:13px;color:#f0f6fc;margin-bottom:6px;'>{html.escape(title)} "
            f"&mdash; <code style='background:#161b22;padding:1px 5px;border-radius:4px;'>{html.escape(str(rep.get('model_label')))}</code></div>"
            f"<div style='display:flex;flex-wrap:wrap;gap:6px;margin-bottom:7px;'>{' '.join(badges)}</div>"
            f"<div style='color:#79c0ff;font-size:12.5px;font-weight:700;margin-bottom:4px;'>Kết luận: {html.escape(verdict_vi)}</div>"
            f"<div style='color:#e6edf3;font-size:13.5px;line-height:1.58;'>{rationale_html}</div>"
            f"{cites_html}{gate_html}{raw_details}</div>"
        )

    if turn.get("mode") == "side_by_side":
        cards = (
            "<div style='display:flex;gap:12px;flex-wrap:wrap;'>"
            + _card(turn.get("baseline_reply"), "Mô hình gốc (A0 chưa huấn luyện)", "#d29922")
            + _card(turn.get("primary_reply"), "Mô hình sau huấn luyện", "#3fb950")
            + "</div>"
        )
    else:
        title_single = "Trợ lý NLP (Hỏi đáp tự do)" if turn.get("mode") == "free_chat" else "Mô hình sau huấn luyện (RAG)"
        cards = _card(turn.get("primary_reply"), title_single, "#3fb950")

    ev_docs = turn.get("evidence_docs") or []
    ev_html = ""
    if ev_docs:
        ev_items = "".join(
            f"<div style='background:#0d1117;border-left:3px solid #388bfd;padding:6px 10px;margin-top:6px;font-size:12px;color:#c9d1d9;'>"
            f"<b>[{html.escape(str(d.get('doc_id')))}]</b> "
            f"<span style='color:#8b949e;'>(điểm: {html.escape(str(d.get('reranker_score') if d.get('reranker_score') is not None else d.get('score')))})</span><br/>"
            f"{html.escape(str(d.get('text') or ''))}</div>"
            for d in ev_docs
        )
        ev_html = (
            f"<details style='margin-top:10px;font-size:12px;color:#8b949e;'>"
            f"<summary style='cursor:pointer;font-weight:600;color:#79c0ff;'>Xem {len(ev_docs)} tài liệu y văn đã truy xuất</summary>"
            f"{ev_items}</details>"
        )

    img_tag = " <span style='background:#1f6feb;color:#fff;padding:1px 6px;border-radius:8px;font-size:11px;'>Kèm ảnh VLM</span>" if turn.get("has_image") else ""
    return (
        f"<div style='margin:12px 0;font-family:system-ui,-apple-system,Segoe UI,sans-serif;'>"
        # User chat bubble (right-aligned)
        f"<div style='display:flex;justify-content:flex-end;margin-bottom:8px;'>"
        f"<div style='max-width:85%;background:#1d4ed8;color:#ffffff;padding:10px 14px;border-radius:14px 14px 4px 14px;font-size:13.5px;line-height:1.45;'>"
        f"<div style='font-size:11px;opacity:0.85;margin-bottom:3px;font-weight:700;'>Bạn · Câu hỏi #{turn.get('turn_id')}{img_tag}</div>"
        f"{html.escape(str(turn.get('question')))}</div></div>"
        # Assistant response container
        f"<div style='background:#161b22;border:1px solid #30363d;border-radius:12px;padding:12px;color:#e6edf3;'>"
        f"{cards}{ev_html}</div></div>"
    )


def display_jupyter_chat_widget(engine: LiveClinicalChatEngine, *, auto_warmup: bool = False) -> Any:
    """Build and display an interactive Vietnamese/English Clinical Chatbot UI directly inside JupyterLab."""
    import ipywidgets as widgets  # type: ignore
    from IPython.display import HTML, display  # type: ignore

    engine.refresh_checkpoints()

    def _render_status_html() -> str:
        st = engine.status()
        ckpt_badge = (
            f"<span style='color:#56d364;font-weight:700;'>{html.escape(str(st['active_checkpoint']))}</span>"
            if st["has_trained_checkpoint"]
            else "<span style='color:#f2cc60;font-weight:700;'>base_zero_shot (chưa tìm thấy checkpoint đã train)</span>"
        )
        cache_note = f"Cache {st['loaded_models_in_cache']}/{st['max_cached_models']} mô hình trên GPU"
        return (
            f"<div style='background:#3b1d1d;border:1px solid #f85149;color:#ffa198;padding:8px 12px;"
            f"border-radius:8px;font-weight:700;font-size:12px;margin-bottom:8px;'>"
            f"Nguyên mẫu nghiên cứu hỗ trợ tra cứu tài liệu y khoa — không phải thiết bị y tế được chứng nhận. ({CLINICAL_DISCLAIMER})</div>"
            f"<div style='background:#0d1117;border:1px solid #30363d;color:#c9d1d9;padding:8px 12px;"
            f"border-radius:8px;font-size:12.5px;margin-bottom:8px;display:flex;flex-wrap:wrap;gap:14px;'>"
            f"<span><b>GPU:</b> {html.escape(str(st['device']))} ({st['vram_allocated_gib']}/{st['vram_total_gib']} GiB)</span>"
            f"<span><b>Mô hình mặc định:</b> {ckpt_badge}</span>"
            f"<span><b>Kho tài liệu:</b> {st['corpus_docs_searchable']:,} bài</span>"
            f"<span><b>Tối ưu A100:</b> {cache_note}</span>"
            f"</div>"
        )

    st_init = engine.status()
    banner = widgets.HTML(_render_status_html())

    mode_dd = widgets.Dropdown(
        options=[
            ("Tra cứu y văn chống bịa (1-1 nhiều lượt)", "single"),
            ("So sánh Mô hình Gốc vs Sau huấn luyện", "side_by_side"),
            ("Hỏi đáp tự do nhiều lượt (Free Chat)", "free_chat"),
        ],
        value="side_by_side",
        description="Chế độ:",
        layout=widgets.Layout(width="360px"),
    )
    ckpt_opts = [(f"{c['run_id']} ({c['training_stage']})", c["run_id"]) for c in st_init["available_checkpoints"]]
    ckpt_dd = widgets.Dropdown(
        options=ckpt_opts,
        value=st_init["active_checkpoint"],
        description="Mô hình:",
        layout=widgets.Layout(width="340px"),
    )
    lang_dd = widgets.Dropdown(
        options=[
            ("Tự động theo câu hỏi", "auto"),
            ("Trả lời Tiếng Việt", "vi"),
            ("Trả lời English", "en"),
        ],
        value="auto",
        description="Ngôn ngữ:",
        layout=widgets.Layout(width="250px"),
    )
    rerank_cb = widgets.Checkbox(value=False, description="Bật Qwen3-Reranker-4B (A6)", indent=False)
    topk_int = widgets.BoundedIntText(value=4, min=1, max=10, description="Top-K:", layout=widgets.Layout(width="150px"))

    # Quick-test buttons for effortless 1-click trials
    preset_buttons: list[Any] = []
    state: dict[str, Any] = {"preset_docs": None, "preset_question": None, "turns_html": []}

    question_tb = widgets.Textarea(
        placeholder="Nhập câu hỏi bằng Tiếng Việt hoặc Tiếng Anh tại đây rồi bấm 'Gửi câu hỏi'...",
        layout=widgets.Layout(width="99%", height="76px"),
    )
    custom_ctx_tb = widgets.Textarea(
        placeholder="(Tùy chọn) Dán đoạn bài báo hoặc tài liệu riêng của bạn để kiểm tra trích dẫn nguyên văn và chống bịa thông tin...",
        layout=widgets.Layout(width="99%", height="72px"),
    )
    img_upload = widgets.FileUpload(accept="image/*", multiple=False, description="Tải ảnh y khoa (VLM)")

    def _make_preset_handler(item: dict[str, Any]) -> Any:
        def _handler(_: Any) -> None:
            state["preset_question"] = item["question"]
            state["preset_docs"] = item.get("context_docs")
            question_tb.value = item["question"]
            custom_ctx_tb.value = ""
            status_lbl.value = f"<span style='color:#79c0ff;'>Đã nạp câu hỏi mẫu: {html.escape(item['case_id'])}. Bấm <b>Gửi câu hỏi</b> để chạy thử!</span>"
        return _handler

    for p in st_init["showcase_presets"][:4]:
        short_lbl = p["label"][:46] + ("..." if len(p["label"]) > 46 else "")
        b = widgets.Button(description=short_lbl, tooltip=p["question"], layout=widgets.Layout(width="auto"))
        b.on_click(_make_preset_handler(p))
        preset_buttons.append(b)

    # Clear stale preset_docs automatically if the user types a brand new question!
    def _on_question_edit(change: dict[str, Any]) -> None:
        if state["preset_question"] is not None and change["new"].strip() != state["preset_question"].strip():
            state["preset_docs"] = None
            state["preset_question"] = None

    question_tb.observe(_on_question_edit, names="value")

    extra_box = widgets.VBox(
        [
            widgets.HBox([lang_dd, rerank_cb, topk_int]),
            custom_ctx_tb,
            img_upload,
        ]
    )
    advanced_acc = widgets.Accordion(children=[extra_box], selected_index=None)
    advanced_acc.set_title(0, "Tùy chọn nâng cao (Ngôn ngữ, Reranker, Dán tài liệu riêng, Ảnh VLM)")

    send_btn = widgets.Button(description="Gửi câu hỏi", button_style="primary", icon="paper-plane")
    warmup_btn = widgets.Button(description="Nạp sẵn mô hình lên GPU", button_style="info", icon="bolt")
    clear_btn = widgets.Button(description="Xóa hội thoại", icon="trash")
    status_lbl = widgets.HTML(
        "<span style='color:#8b949e;'>Sẵn sàng. Chọn câu hỏi mẫu hoặc nhập câu hỏi bất kỳ của bạn bên dưới.</span>"
    )

    chat_history_html = widgets.HTML(
        "<div style='background:#0d1117;border:1px solid #30363d;border-radius:10px;padding:14px;min-height:140px;"
        "max-height:520px;overflow-y:auto;color:#8b949e;font-family:system-ui,sans-serif;font-size:13px;'>"
        "<b style='color:#f0f6fc;'>Ô Chatbot đã sẵn sàng trên Web Lab!</b><br/>"
        "• Chọn <b>So sánh Mô hình Gốc vs Sau huấn luyện</b> để xem rõ sự khác biệt ngay cạnh nhau.<br/>"
        "• Chọn <b>Tra cứu y văn chống bịa</b> để kiểm chứng trích dẫn nguyên văn và cơ chế tự từ chối.<br/>"
        "• Chọn <b>Hỏi đáp tự do</b> để trò chuyện nhiều lượt trực tiếp bằng Tiếng Việt hoặc Tiếng Anh."
        "</div>"
    )

    def _render_chat_box() -> None:
        inner = "".join(state["turns_html"])
        chat_history_html.value = (
            "<div style='background:#0d1117;border:1px solid #30363d;border-radius:10px;padding:12px;"
            "min-height:140px;max-height:540px;overflow-y:auto;'>"
            + inner
            + "</div>"
        )

    def _on_warmup(_: Any) -> None:
        warmup_btn.disabled = True
        send_btn.disabled = True
        status_lbl.value = "<span style='color:#79c0ff;'>Đang nạp trọng số mô hình lên GPU A100...</span>"
        try:
            res = engine.warmup(ckpt_dd.value)
            banner.value = _render_status_html()
            status_lbl.value = (
                f"<span style='color:#56d364;'>Đã nạp sẵn <b>{html.escape(str(res['warmed_checkpoint']))}</b> "
                f"lên GPU trong {res['warmup_ms'] / 1000.0:.1f} giây.</span>"
            )
        except Exception as exc:
            status_lbl.value = f"<span style='color:#ff7b72;'>Lỗi nạp mô hình: {html.escape(str(exc))}</span>"
        finally:
            warmup_btn.disabled = False
            send_btn.disabled = False

    def _on_send(_: Any) -> None:
        q = question_tb.value.strip()
        if not q:
            status_lbl.value = "<span style='color:#d29922;'>Vui lòng nhập câu hỏi trước khi gửi.</span>"
            return
        send_btn.disabled = True
        warmup_btn.disabled = True
        status_lbl.value = "<span style='color:#79c0ff;'>Đang truy hồi tài liệu &amp; sinh câu trả lời trên GPU (lượt đầu nạp trọng số mất ~20s, các lượt sau rất nhanh)...</span>"
        tmp_img: Path | None = None
        try:
            if img_upload.value:
                up = img_upload.value[0] if isinstance(img_upload.value, (list, tuple)) else next(iter(img_upload.value.values()))
                suffix = Path(up.get("name", "img.png")).suffix or ".png"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                    tf.write(bytes(up["content"]))
                    tmp_img = Path(tf.name)
            turn = engine.chat_turn(
                q,
                mode=mode_dd.value,
                checkpoint_id=ckpt_dd.value,
                top_k=int(topk_int.value),
                use_reranker=bool(rerank_cb.value),
                custom_context_text=custom_ctx_tb.value.strip() or None,
                preset_docs=state["preset_docs"],
                image_path=tmp_img,
                response_language=lang_dd.value,
            )
            state["turns_html"].append(format_turn_html(turn))
            _render_chat_box()
            banner.value = _render_status_html()
            status_lbl.value = f"<span style='color:#56d364;'>Hoàn tất câu hỏi #{turn['turn_id']}. Bạn có thể tiếp tục đặt câu hỏi bên dưới.</span>"
            question_tb.value = ""
            state["preset_docs"] = None
            state["preset_question"] = None
        except Exception as exc:
            status_lbl.value = f"<span style='color:#ff7b72;'>Lỗi: {html.escape(str(exc))}</span>"
        finally:
            if tmp_img and tmp_img.exists():
                tmp_img.unlink(missing_ok=True)
            send_btn.disabled = False
            warmup_btn.disabled = False

    def _on_clear(_: Any) -> None:
        engine.reset_history()
        state["turns_html"].clear()
        chat_history_html.value = (
            "<div style='background:#0d1117;border:1px solid #30363d;border-radius:10px;padding:14px;"
            "min-height:120px;color:#8b949e;font-family:system-ui,sans-serif;font-size:13px;'>"
            "Đã xóa lịch sử hội thoại. Bạn có thể bắt đầu phiên hỏi đáp mới bên dưới.</div>"
        )
        status_lbl.value = "<span style='color:#8b949e;'>Đã xóa lịch sử hội thoại.</span>"

    send_btn.on_click(_on_send)
    warmup_btn.on_click(_on_warmup)
    clear_btn.on_click(_on_clear)

    quick_row = widgets.HBox(
        preset_buttons,
        layout=widgets.Layout(display="flex", flex_flow="row wrap", gap="6px", margin="4px 0 6px 0"),
    )
    controls = widgets.VBox(
        [
            banner,
            widgets.HBox([mode_dd, ckpt_dd]),
            widgets.HTML("<div style='font-size:12px;color:#8b949e;margin-top:4px;'><b>Thử nhanh 1-click:</b></div>"),
            quick_row,
            chat_history_html,
            question_tb,
            widgets.HBox([send_btn, warmup_btn, clear_btn, status_lbl]),
            advanced_acc,
        ]
    )
    display(controls)
    if auto_warmup:
        _on_warmup(None)
    return None
