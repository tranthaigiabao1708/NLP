"""FastAPI + Self-Contained Dark-Mode Live Clinical RAG & Free Chat Web UI (Spec v2.1).

Uses strictly relative `./api/...` endpoints so it works identically on:
  - Direct local/Web Lab ports (http://127.0.0.1:8010/)
  - JupyterHub / Cole Web Lab reverse proxy (https://labs.cole.vn/gpu/<id>/proxy/8010/)

Enforces mandatory Clinical Disclaimer & zero AI-hype string lint.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from clinical_biomed_nlp.showcase.live_chat_engine import LiveClinicalChatEngine
from clinical_biomed_nlp.showcase.media_kit import CLINICAL_DISCLAIMER, FORBIDDEN_AI_HYPE_STRINGS


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    mode: str = "side_by_side"
    checkpoint_id: str | None = None
    top_k: int = Field(default=4, ge=1, le=10)
    use_reranker: bool = False
    custom_context_text: str | None = None
    preset_docs: list[dict[str, Any]] | None = None
    max_new_tokens: int = Field(default=512, ge=32, le=1024)
    response_language: str = "auto"


class WarmupRequest(BaseModel):
    checkpoint_id: str | None = None


def render_live_chat_web_html() -> str:
    """Return the complete self-contained HTML/CSS/JS live clinical chatbot interface."""
    html_text = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Chatbot Kiểm Thử Mô Hình NLP — A100 80 GB Web Lab</title>
<style>
  :root {{
    --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e;
    --blue:#2f81f7; --green:#3fb950; --red:#f85149; --amber:#d29922; --purple:#a371f7;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); height:100vh; display:flex; flex-direction:column; }}
  .disclaimer {{ background:#3b1d1d; border-bottom:1px solid var(--red); color:#ffa198; padding:8px 16px; font-size:12px; font-weight:700; text-align:center; letter-spacing:0.3px; }}
  .layout {{ flex:1; display:grid; grid-template-columns:340px 1fr; min-height:0; }}
  .sidebar {{ background:var(--panel); border-right:1px solid var(--border); padding:16px; overflow-y:auto; display:flex; flex-direction:column; gap:12px; }}
  .sidebar h2 {{ margin:0; font-size:16px; color:#f0f6fc; }}
  .field label {{ display:block; font-size:12px; color:var(--muted); margin-bottom:4px; font-weight:600; }}
  .field select, .field textarea, .field input[type="number"], .field input[type="file"] {{
    width:100%; background:var(--bg); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:7px 9px; font-size:13px;
  }}
  .field textarea {{ resize:vertical; min-height:66px; }}
  .row-inline {{ display:flex; align-items:center; justify-content:space-between; gap:8px; font-size:12.5px; }}
  .btn {{ background:var(--blue); color:#fff; border:none; border-radius:8px; padding:9px 14px; font-weight:600; cursor:pointer; font-size:13px; }}
  .btn:disabled {{ opacity:0.5; cursor:not-allowed; }}
  .btn.secondary {{ background:#21262d; border:1px solid var(--border); color:var(--text); }}
  .preset-list {{ display:flex; flex-direction:column; gap:6px; }}
  .preset-btn {{ text-align:left; background:#0d1117; border:1px solid var(--border); color:#c9d1d9; border-radius:6px; padding:7px 9px; font-size:12px; cursor:pointer; line-height:1.35; }}
  .preset-btn:hover {{ border-color:var(--blue); color:#fff; }}
  .status-box {{ background:var(--bg); border:1px solid var(--border); border-radius:8px; padding:10px; font-size:12px; color:var(--muted); line-height:1.55; }}
  .main {{ display:flex; flex-direction:column; min-height:0; }}
  .messages {{ flex:1; overflow-y:auto; padding:18px 22px; display:flex; flex-direction:column; gap:14px; }}
  .user-row {{ display:flex; justify-content:flex-end; }}
  .user-bubble {{ max-width:82%; background:#1d4ed8; color:#fff; padding:10px 14px; border-radius:14px 14px 4px 14px; font-size:14px; line-height:1.45; }}
  .user-meta {{ font-size:11px; opacity:0.85; font-weight:700; margin-bottom:3px; }}
  .turn {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:14px 16px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
  .reply-card {{ background:var(--bg); border:1px solid var(--border); border-radius:10px; padding:12px; min-width:0; }}
  .reply-card.aligned {{ border-left:4px solid var(--green); }}
  .reply-card.baseline {{ border-left:4px solid var(--amber); }}
  .reply-card.abstain {{ border-left:4px solid var(--purple); }}
  .badges {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:8px; }}
  .badge {{ font-size:11px; font-weight:700; padding:3px 8px; border-radius:999px; border:1px solid var(--border); }}
  .badge.ok {{ background:#12261e; color:#56d364; border-color:#238636; }}
  .badge.fail {{ background:#2d1618; color:#ff7b72; border-color:#da3633; }}
  .badge.abstain {{ background:#271c3a; color:#d2a8ff; border-color:#8957e5; }}
  .badge.info {{ background:#161f2e; color:#79c0ff; border-color:#1f6feb; }}
  .rationale {{ font-size:13.5px; line-height:1.58; margin:6px 0 8px; color:#e6edf3; white-space:pre-wrap; }}
  .quote-box {{ background:#161b22; border-left:3px solid var(--blue); padding:7px 10px; font-size:12px; color:#c9d1d9; margin-top:6px; border-radius:4px; }}
  details {{ margin-top:8px; font-size:12px; color:var(--muted); }}
  details summary {{ cursor:pointer; }}
  details pre {{ background:#090c10; padding:8px; border-radius:6px; overflow-x:auto; color:#c9d1d9; white-space:pre-wrap; }}
  .composer {{ border-top:1px solid var(--border); background:var(--panel); padding:12px 18px; display:flex; gap:10px; align-items:flex-end; }}
  .composer textarea {{ flex:1; background:var(--bg); color:var(--text); border:1px solid var(--border); border-radius:10px; padding:10px 12px; font-size:14px; resize:none; min-height:48px; max-height:140px; font-family:inherit; }}
  .typing {{ color:#79c0ff; font-size:13px; font-style:italic; }}
</style>
</head>
<body>
  <div class="disclaimer">Nguyên mẫu nghiên cứu hỗ trợ tra cứu tài liệu y khoa — không phải thiết bị y tế được chứng nhận. ({CLINICAL_DISCLAIMER})</div>
  <div class="layout">
    <aside class="sidebar">
      <h2>Ô Chatbot Tự Kiểm Thử (A100)</h2>
      <div id="statusBox" class="status-box">Đang kiểm tra GPU &amp; checkpoint đã huấn luyện...</div>
      <button class="btn secondary" id="warmupBtn" type="button">Nạp sẵn mô hình lên GPU</button>

      <div class="field">
        <label for="modeSelect">Chế độ tương tác</label>
        <select id="modeSelect">
          <option value="side_by_side">So sánh Mô hình Gốc vs Sau huấn luyện</option>
          <option value="single">Tra cứu y văn chống bịa (1-1 nhiều lượt)</option>
          <option value="free_chat">Hỏi đáp tự do nhiều lượt (Free Chat)</option>
        </select>
      </div>

      <div class="field">
        <label for="ckptSelect">Checkpoint đang sử dụng</label>
        <select id="ckptSelect"></select>
      </div>

      <div class="field">
        <label for="langSelect">Ngôn ngữ trả lời</label>
        <select id="langSelect">
          <option value="auto">Tự động theo ngôn ngữ câu hỏi</option>
          <option value="vi">Tiếng Việt (giữ nguyên trích dẫn gốc)</option>
          <option value="en">English</option>
        </select>
      </div>

      <div class="row-inline">
        <label for="rerankCheck"><input id="rerankCheck" type="checkbox"/> Bật Qwen3-Reranker-4B</label>
        <label>Top-K <input id="topKInput" type="number" min="1" max="10" value="4" style="width:56px"/></label>
      </div>

      <div class="field">
        <label for="customCtx">Dán đoạn tài liệu riêng (Tùy chọn)</label>
        <textarea id="customCtx" placeholder="Dán tóm tắt bài báo y khoa để kiểm tra trích dẫn nguyên văn và cơ chế tự từ chối..."></textarea>
      </div>

      <div class="field">
        <label for="imgInput">Tải ảnh y khoa (Tùy chọn VLM)</label>
        <input id="imgInput" type="file" accept="image/*"/>
      </div>

      <div class="field">
        <label>Câu hỏi mẫu thử nhanh 1-click</label>
        <div id="presetList" class="preset-list"></div>
      </div>

      <button class="btn secondary" id="resetBtn" type="button">Xóa lịch sử hội thoại</button>
    </aside>

    <main class="main">
      <div id="messages" class="messages">
        <div class="turn">
          <div style="font-weight:700;font-size:15px;color:#f0f6fc;margin-bottom:6px;">Sẵn sàng — Nhập câu hỏi bên dưới hoặc bấm 1 câu hỏi mẫu bên trái</div>
          <div class="rationale" style="color:#8b949e;margin:0;">
            • Chọn <b>So sánh Mô hình Gốc vs Sau huấn luyện</b> để thấy trực tiếp sự khác biệt.<br/>
            • Chọn <b>Tra cứu y văn chống bịa</b> để kiểm tra trích dẫn nguyên văn (Tier-1), độ bám sát (Tier-2) và tự từ chối khi thiếu căn cứ.<br/>
            • Chọn <b>Hỏi đáp tự do</b> để chat trực tiếp bằng Tiếng Việt hoặc Tiếng Anh. (Nhấn Enter để gửi, Shift+Enter để xuống dòng.)
          </div>
        </div>
      </div>

      <form id="chatForm" class="composer">
        <textarea id="questionInput" placeholder="Nhập câu hỏi bằng Tiếng Việt hoặc Tiếng Anh rồi nhấn Enter để gửi..."></textarea>
        <button id="sendBtn" class="btn" type="submit">Gửi</button>
      </form>
    </main>
  </div>

<script>
let selectedPresetDocs = null;
let selectedPresetQuestion = null;

const VERDICT_VI = {{
  SUPPORTED: 'Được bằng chứng hỗ trợ (SUPPORTED)',
  SUPPORTED_YES: 'Được bằng chứng hỗ trợ (SUPPORTED_YES)',
  REFUTED: 'Bị bằng chứng bác bỏ (REFUTED)',
  ABSTAIN_INSUFFICIENT_EVIDENCE: 'Từ chối kết luận — thiếu bằng chứng',
  ABSTAIN_CONFLICTING_EVIDENCE: 'Từ chối kết luận — dữ liệu trái chiều',
  ABSTAIN_INSUFFICIENT_VISUAL_EVIDENCE: 'Từ chối kết luận — hình ảnh không đủ dữ liệu',
  FREE_CHAT: 'Hỏi đáp tự do (Free Chat)',
  RAW_RESPONSE: 'Lỗi định dạng — hiển thị dữ liệu thô',
}};

function esc(s) {{
  return String(s ?? '').replace(/[&<>"']/g, m => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[m]));
}}

function renderReplyCard(rep, cssClass, title, isFree) {{
  if (!rep) return '';
  const parsed = rep.parsed_output || {{}};
  const abstain = Boolean(rep.abstain_active);
  const t1 = rep.tier1_citation || {{}};
  const t2 = rep.tier2_faithfulness || {{}};
  const badges = [];
  const sec = (Number(rep.latency_ms || 0) / 1000).toFixed(1);

  badges.push(`<span class="badge info">${{sec}}s (${{esc(rep.latency_ms)}} ms)</span>`);
  if (isFree) {{
    badges.push('<span class="badge info">Hỏi đáp tự do</span>');
  }} else {{
    badges.push(rep.json_schema_valid
      ? '<span class="badge ok">Đúng định dạng · JSON OK</span>'
      : '<span class="badge fail">Lỗi định dạng · JSON Invalid</span>');

    if (abstain) {{
      badges.push('<span class="badge abstain">Tự từ chối an toàn · ABSTAIN SHIELD</span>');
    }} else if (t1.exact_all_valid === true) {{
      badges.push('<span class="badge ok">Đạt trích dẫn nguyên văn · Tier-1 Exact Quote PASS</span>');
    }} else if (t1.exact_all_valid === false) {{
      badges.push('<span class="badge fail">Chưa xác minh trích dẫn · Tier-1 Citation UNVERIFIED</span>');
    }}

    if (!abstain && t2.faithful === true) {{
      badges.push('<span class="badge ok">Bám sát tài liệu · Tier-2 Faithful</span>');
    }} else if (!abstain && t2.faithful === false) {{
      badges.push('<span class="badge fail">Chưa bám sát · Tier-2 Unsupported</span>');
    }}
  }}

  const rawVerdict = parsed.verdict || parsed.answer_choice || 'RAW_RESPONSE';
  const verdictVi = VERDICT_VI[rawVerdict] || rawVerdict;
  const rationale = parsed.clinical_rationale || rep.raw_text || '';
  const cites = (parsed.citations || []).map(c =>
    `<div class="quote-box"><strong>[${{esc(c.doc_id)}}]</strong> &ldquo;${{esc(c.verbatim_quote)}}&rdquo;</div>`
  ).join('');
  const gateNote = rep.abstention_gate_triggered
    ? `<div class="quote-box" style="border-left-color:#d29922">Cổng kiểm soát kích hoạt: ${{esc(rep.abstention_gate_reason)}}</div>`
    : '';
  const rawBlock = isFree ? '' : `<details><summary>Xem dữ liệu kỹ thuật gốc (Raw JSON / Output)</summary><pre>${{esc(rep.raw_text)}}</pre></details>`;

  return `
    <div class="reply-card ${{abstain ? 'abstain' : cssClass}}">
      <div style="font-weight:700;font-size:13px;margin-bottom:6px;">${{esc(title)}} &mdash; <code>${{esc(rep.model_label)}}</code></div>
      <div class="badges">${{badges.join('')}}</div>
      <div style="font-size:12.5px;color:#79c0ff;font-weight:700;">Kết luận: ${{esc(verdictVi)}}</div>
      <div class="rationale">${{esc(rationale)}}</div>
      ${{cites}}
      ${{gateNote}}
      ${{rawBlock}}
    </div>`;
}}

function appendTurn(turn) {{
  const box = document.getElementById('messages');
  const isFree = turn.mode === 'free_chat' && !turn.has_image;
  const evHtml = (turn.evidence_docs || []).map(d =>
    `<div class="quote-box"><strong>[${{esc(d.doc_id)}}]</strong> (điểm: ${{esc(d.reranker_score ?? d.score)}})<br/>${{esc(d.text)}}</div>`
  ).join('');
  const bodyHtml = turn.mode === 'side_by_side'
    ? `<div class="grid2">
         ${{renderReplyCard(turn.baseline_reply, 'baseline', 'Mô hình gốc (A0 chưa huấn luyện)', false)}}
         ${{renderReplyCard(turn.primary_reply, 'aligned', 'Mô hình sau huấn luyện', false)}}
       </div>`
    : renderReplyCard(turn.primary_reply, 'aligned', isFree ? 'Trợ lý NLP (Hỏi đáp tự do)' : 'Mô hình sau huấn luyện', isFree);

  const userDiv = document.createElement('div');
  userDiv.className = 'user-row';
  userDiv.innerHTML = `
    <div class="user-bubble">
      <div class="user-meta">Bạn · Câu hỏi #${{turn.turn_id}}${{turn.has_image ? ' [Kèm ảnh VLM]' : ''}}</div>
      ${{esc(turn.question)}}
    </div>`;
  box.appendChild(userDiv);

  const div = document.createElement('div');
  div.className = 'turn';
  div.innerHTML = `
    ${{bodyHtml}}
    ${{evHtml ? `<details><summary>Xem ${{turn.evidence_docs.length}} tài liệu y văn đã truy xuất</summary>${{evHtml}}</details>` : ''}}
  `;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}}

async function loadStatus() {{
  const res = await fetch('./api/status');
  const data = await res.json();
  document.getElementById('statusBox').innerHTML =
    `<strong>GPU:</strong> ${{esc(data.device)}}<br/>` +
    `<strong>VRAM đang dùng:</strong> ${{esc(data.vram_allocated_gib)}} / ${{esc(data.vram_total_gib)}} GiB<br/>` +
    `<strong>Bộ đệm mô hình:</strong> ${{esc(data.loaded_models_in_cache)}} / ${{esc(data.max_cached_models)}}<br/>` +
    `<strong>Kho tài liệu tra cứu:</strong> ${{esc(data.corpus_docs_searchable)}} bài`;

  const sel = document.getElementById('ckptSelect');
  const prevVal = sel.value;
  sel.innerHTML = '';
  for (const c of data.available_checkpoints || []) {{
    const opt = document.createElement('option');
    opt.value = c.run_id;
    opt.textContent = `${{c.run_id}} (${{c.training_stage}})`;
    if ((prevVal && c.run_id === prevVal) || (!prevVal && c.run_id === data.active_checkpoint)) opt.selected = true;
    sel.appendChild(opt);
  }}

  const pList = document.getElementById('presetList');
  if (pList.childElementCount === 0) {{
    for (const p of data.showcase_presets || []) {{
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'preset-btn';
      btn.textContent = p.label;
      btn.onclick = () => {{
        document.getElementById('questionInput').value = p.question;
        selectedPresetQuestion = p.question;
        selectedPresetDocs = p.context_docs || null;
        document.getElementById('customCtx').value = '';
        document.getElementById('questionInput').focus();
      }};
      pList.appendChild(btn);
    }}
  }}
}}

document.getElementById('questionInput').addEventListener('input', (e) => {{
  if (selectedPresetQuestion !== null && e.target.value.trim() !== selectedPresetQuestion.trim()) {{
    selectedPresetDocs = null;
    selectedPresetQuestion = null;
  }}
}});

document.getElementById('questionInput').addEventListener('keydown', (e) => {{
  if (e.key === 'Enter' && !e.shiftKey) {{
    e.preventDefault();
    document.getElementById('chatForm').requestSubmit();
  }}
}});

document.getElementById('warmupBtn').addEventListener('click', async () => {{
  const btn = document.getElementById('warmupBtn');
  btn.disabled = true;
  btn.textContent = 'Đang nạp mô hình lên GPU...';
  try {{
    const res = await fetch('./api/warmup', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ checkpoint_id: document.getElementById('ckptSelect').value }}),
    }});
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Warmup failed');
    await loadStatus();
    btn.textContent = `Đã nạp sẵn (${{(data.warmup_ms / 1000).toFixed(1)}}s)`;
  }} catch (err) {{
    alert('Lỗi nạp mô hình: ' + err.message);
    btn.textContent = 'Nạp sẵn mô hình lên GPU';
  }} finally {{
    btn.disabled = false;
  }}
}});

document.getElementById('chatForm').addEventListener('submit', async (e) => {{
  e.preventDefault();
  const qEl = document.getElementById('questionInput');
  const q = qEl.value.trim();
  if (!q) return;

  const sendBtn = document.getElementById('sendBtn');
  const box = document.getElementById('messages');
  const loadingDiv = document.createElement('div');
  loadingDiv.className = 'turn typing';
  loadingDiv.textContent = 'Đang truy hồi tài liệu & sinh câu trả lời trên GPU NVIDIA A100...';
  box.appendChild(loadingDiv);
  box.scrollTop = box.scrollHeight;

  sendBtn.disabled = true;
  sendBtn.textContent = 'Đang chạy...';
  try {{
    const imgFile = document.getElementById('imgInput').files[0];
    let resp;
    if (imgFile) {{
      const fd = new FormData();
      fd.append('question', q);
      fd.append('mode', document.getElementById('modeSelect').value);
      fd.append('checkpoint_id', document.getElementById('ckptSelect').value);
      fd.append('response_language', document.getElementById('langSelect').value);
      fd.append('image', imgFile);
      resp = await fetch('./api/chat/image', {{ method: 'POST', body: fd }});
    }} else {{
      const payload = {{
        question: q,
        mode: document.getElementById('modeSelect').value,
        checkpoint_id: document.getElementById('ckptSelect').value,
        top_k: Number(document.getElementById('topKInput').value || 4),
        use_reranker: document.getElementById('rerankCheck').checked,
        custom_context_text: document.getElementById('customCtx').value.trim() || null,
        preset_docs: selectedPresetDocs,
        response_language: document.getElementById('langSelect').value,
      }};
      resp = await fetch('./api/chat', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify(payload),
      }});
    }}
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Inference request failed');
    loadingDiv.remove();
    appendTurn(data);
    qEl.value = '';
    selectedPresetDocs = null;
    selectedPresetQuestion = null;
    document.getElementById('imgInput').value = '';
    await loadStatus();
  }} catch (err) {{
    loadingDiv.remove();
    alert('Lỗi xử lý câu hỏi: ' + err.message);
  }} finally {{
    sendBtn.disabled = false;
    sendBtn.textContent = 'Gửi';
  }}
}});

document.getElementById('resetBtn').addEventListener('click', async () => {{
  await fetch('./api/reset', {{ method: 'POST' }});
  document.getElementById('messages').innerHTML = '';
}});

loadStatus();
</script>
</body>
</html>"""

    for forbidden in FORBIDDEN_AI_HYPE_STRINGS:
        if forbidden.lower() in html_text.lower():
            raise ValueError(f"LIVE CHAT UI COPY LINT VIOLATION: Forbidden hype string '{forbidden}' found!")
    return html_text


def create_chat_app(engine: LiveClinicalChatEngine) -> Any:
    """Create FastAPI web application serving the Live Clinical RAG & Free Chat Web UI."""
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # type: ignore
    from fastapi.responses import HTMLResponse  # type: ignore

    app = FastAPI(title="Clinical Biomedical RAG Live Audit Chat (Spec v2.1)")
    html_page = render_live_chat_web_html()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return html_page

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        engine.refresh_checkpoints()
        return engine.status()

    @app.post("/api/warmup")
    def api_warmup(req: WarmupRequest) -> dict[str, Any]:
        try:
            return engine.warmup(checkpoint_id=req.checkpoint_id)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/chat")
    def api_chat(req: ChatRequest) -> dict[str, Any]:
        try:
            return engine.chat_turn(
                req.question,
                mode=req.mode,
                checkpoint_id=req.checkpoint_id,
                top_k=req.top_k,
                use_reranker=req.use_reranker,
                custom_context_text=req.custom_context_text,
                preset_docs=req.preset_docs,
                max_new_tokens=req.max_new_tokens,
                response_language=req.response_language,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/chat/image")
    async def api_chat_image(
        question: str = Form(...),
        mode: str = Form("single"),
        checkpoint_id: str | None = Form(None),
        response_language: str = Form("auto"),
        image: UploadFile = File(...),
    ) -> dict[str, Any]:
        suffix = Path(image.filename or "upload.png").suffix or ".png"
        tmp_path: Path | None = None
        try:
            raw = await image.read()
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                tf.write(raw)
                tmp_path = Path(tf.name)
            return engine.chat_turn(
                question,
                mode=mode,
                checkpoint_id=checkpoint_id,
                image_path=tmp_path,
                response_language=response_language,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            if tmp_path and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    @app.post("/api/reset")
    def api_reset() -> dict[str, str]:
        engine.reset_history()
        return {"status": "cleared"}

    return app
