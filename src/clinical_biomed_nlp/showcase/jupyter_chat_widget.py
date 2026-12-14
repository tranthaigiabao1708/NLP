"""Native JupyterLab Inline Live Clinical RAG & VLM Chat Widget (ipywidgets inside NB07).

Runs directly inside a JupyterLab cell with ZERO extra port or reverse-proxy setup required!
"""

from __future__ import annotations

import html
import tempfile
from pathlib import Path
from typing import Any

from clinical_biomed_nlp.showcase.live_chat_engine import LiveClinicalChatEngine
from clinical_biomed_nlp.showcase.media_kit import CLINICAL_DISCLAIMER


def format_turn_html(turn: dict[str, Any]) -> str:
    """Render one completed chat turn into clean dark-mode HTML suitable for JupyterLab Output."""

    def _card(rep: dict[str, Any] | None, title: str, border_color: str) -> str:
        if not rep:
            return ""
        parsed = rep.get("parsed_output") or {}
        abstain = bool(rep.get("abstain_active"))
        t1 = rep.get("tier1_citation") or {}
        t2 = rep.get("tier2_faithfulness") or {}

        badges = [f"<span style='background:#161f2e;color:#79c0ff;padding:2px 7px;border-radius:10px;font-size:11px;'>{rep.get('latency_ms')} ms</span>"]
        if abstain:
            badges.append("<span style='background:#271c3a;color:#d2a8ff;padding:2px 7px;border-radius:10px;font-size:11px;font-weight:700;'>ABSTAIN SHIELD</span>")
        elif t1.get("exact_all_valid") is True:
            badges.append("<span style='background:#12261e;color:#56d364;padding:2px 7px;border-radius:10px;font-size:11px;font-weight:700;'>Tier-1 Exact Quote PASS</span>")
        elif t1.get("exact_all_valid") is False:
            badges.append("<span style='background:#2d1618;color:#ff7b72;padding:2px 7px;border-radius:10px;font-size:11px;font-weight:700;'>Tier-1 Citation UNVERIFIED</span>")

        if not abstain and t2.get("faithful") is True:
            badges.append("<span style='background:#12261e;color:#56d364;padding:2px 7px;border-radius:10px;font-size:11px;'>Tier-2 Faithful</span>")
        elif not abstain and t2.get("faithful") is False:
            badges.append("<span style='background:#2d1618;color:#ff7b72;padding:2px 7px;border-radius:10px;font-size:11px;'>Tier-2 Unsupported</span>")

        verdict = parsed.get("verdict") or parsed.get("answer_choice") or "RAW_OUTPUT"
        rationale = parsed.get("clinical_rationale") or rep.get("raw_text") or ""
        cites_html = "".join(
            f"<div style='background:#161b22;border-left:3px solid #2f81f7;padding:5px 8px;margin-top:5px;font-size:12px;'>"
            f"<b>[{html.escape(str(c.get('doc_id')))}]</b> &ldquo;{html.escape(str(c.get('verbatim_quote')))}&rdquo;</div>"
            for c in (parsed.get("citations") or [])
        )
        col = "#8957e5" if abstain else border_color
        return (
            f"<div style='flex:1;background:#0d1117;border:1px solid #30363d;border-left:4px solid {col};border-radius:8px;padding:10px;'>"
            f"<div style='font-weight:700;font-size:13px;color:#f0f6fc;margin-bottom:5px;'>{html.escape(title)} — <code>{html.escape(str(rep.get('model_label')))}</code></div>"
            f"<div style='display:flex;flex-wrap:wrap;gap:6px;margin-bottom:6px;'>{' '.join(badges)}</div>"
            f"<div style='color:#79c0ff;font-size:12px;font-weight:700;'>Verdict: {html.escape(str(verdict))}</div>"
            f"<div style='color:#e6edf3;font-size:13px;margin-top:4px;line-height:1.5;'>{html.escape(str(rationale))}</div>"
            f"{cites_html}</div>"
        )

    if turn.get("mode") == "side_by_side":
        cards = (
            "<div style='display:flex;gap:10px;'>"
            + _card(turn.get("baseline_reply"), "Baseline (A0 Zero-Shot)", "#d29922")
            + _card(turn.get("primary_reply"), "Aligned System", "#3fb950")
            + "</div>"
        )
    else:
        cards = _card(turn.get("primary_reply"), "Aligned System", "#3fb950")

    return (
        f"<div style='background:#161b22;border:1px solid #30363d;border-radius:10px;padding:12px;margin:10px 0;color:#e6edf3;font-family:system-ui,sans-serif;'>"
        f"<div style='font-weight:700;font-size:14px;margin-bottom:8px;'>Q{turn.get('turn_id')}: {html.escape(str(turn.get('question')))}</div>"
        f"{cards}</div>"
    )


def display_jupyter_chat_widget(engine: LiveClinicalChatEngine) -> Any:
    """Build and display an interactive Clinical RAG Chat UI directly inside a JupyterLab cell."""
    import ipywidgets as widgets  # type: ignore
    from IPython.display import HTML, display  # type: ignore

    st = engine.status()
    banner = widgets.HTML(
        f"<div style='background:#3b1d1d;border:1px solid #f85149;color:#ffa198;padding:8px 12px;"
        f"border-radius:6px;font-weight:700;font-size:12px;margin-bottom:8px;'>{CLINICAL_DISCLAIMER}</div>"
        f"<div style='color:#8b949e;font-size:12px;margin-bottom:8px;'>Device: <b>{html.escape(str(st['device']))}</b> | "
        f"Searchable Docs: <b>{st['corpus_docs_searchable']}</b></div>"
    )

    mode_dd = widgets.Dropdown(
        options=[("Side-by-Side (Base A0 vs Aligned)", "side_by_side"), ("Single Chat (Multi-Turn)", "single")],
        value="side_by_side",
        description="Mode:",
    )
    ckpt_opts = [(f"{c['run_id']} ({c['training_stage']})", c["run_id"]) for c in st["available_checkpoints"]]
    ckpt_dd = widgets.Dropdown(options=ckpt_opts, value=st["active_checkpoint"], description="Model:")
    rerank_cb = widgets.Checkbox(value=False, description="Qwen3-Reranker-4B (A6)")
    topk_int = widgets.BoundedIntText(value=4, min=1, max=10, description="Top-K:", layout=widgets.Layout(width="160px"))

    preset_map = {"-- Chọn nhanh câu hỏi Showcase Pool --": None}
    for p in st["showcase_presets"]:
        preset_map[p["label"]] = p
    preset_dd = widgets.Dropdown(options=list(preset_map.keys()), description="Preset:", layout=widgets.Layout(width="98%"))

    question_tb = widgets.Textarea(
        placeholder="Nhập câu hỏi lâm sàng bất kỳ (hoặc chọn Preset ở trên)...",
        layout=widgets.Layout(width="98%", height="72px"),
    )
    custom_ctx_tb = widgets.Textarea(
        placeholder="(Tùy chọn) Dán đoạn tóm tắt bài báo PubMed riêng để thử trích dẫn / chống ảo giác...",
        layout=widgets.Layout(width="98%", height="64px"),
    )
    img_upload = widgets.FileUpload(accept="image/*", multiple=False, description="Ảnh Y Khoa (VLM)")
    send_btn = widgets.Button(description="Gửi câu hỏi", button_style="primary")
    clear_btn = widgets.Button(description="Xóa hội thoại")
    status_lbl = widgets.HTML("")
    chat_out = widgets.Output()

    state: dict[str, Any] = {"preset_docs": None}

    def _on_preset_change(change: dict[str, Any]) -> None:
        item = preset_map.get(change["new"])
        if item:
            question_tb.value = item["question"]
            state["preset_docs"] = item.get("context_docs")
            custom_ctx_tb.value = ""

    preset_dd.observe(_on_preset_change, names="value")

    def _on_send(_: Any) -> None:
        q = question_tb.value.strip()
        if not q:
            status_lbl.value = "<span style='color:#d29922;'>Vui lòng nhập câu hỏi trước khi gửi.</span>"
            return
        send_btn.disabled = True
        status_lbl.value = "<span style='color:#79c0ff;'>Đang truy hồi bằng chứng &amp; sinh câu trả lời trên GPU...</span>"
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
            )
            with chat_out:
                display(HTML(format_turn_html(turn)))
            status_lbl.value = "<span style='color:#56d364;'>Hoàn tất.</span>"
            state["preset_docs"] = None
        except Exception as exc:
            status_lbl.value = f"<span style='color:#ff7b72;'>Lỗi: {html.escape(str(exc))}</span>"
        finally:
            if tmp_img and tmp_img.exists():
                tmp_img.unlink(missing_ok=True)
            send_btn.disabled = False

    def _on_clear(_: Any) -> None:
        engine.reset_history()
        chat_out.clear_output()
        status_lbl.value = "<span style='color:#8b949e;'>Đã xóa lịch sử hội thoại.</span>"

    send_btn.on_click(_on_send)
    clear_btn.on_click(_on_clear)

    controls = widgets.VBox(
        [
            banner,
            widgets.HBox([mode_dd, ckpt_dd]),
            widgets.HBox([rerank_cb, topk_int, img_upload]),
            preset_dd,
            question_tb,
            custom_ctx_tb,
            widgets.HBox([send_btn, clear_btn, status_lbl]),
            chat_out,
        ]
    )
    display(controls)
    return controls
