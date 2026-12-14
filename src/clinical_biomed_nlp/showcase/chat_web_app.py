"""FastAPI + Self-Contained Dark-Mode Live Clinical RAG Chat Web UI (Spec v2.1).

Uses strictly relative `./api/...` endpoints so it works identically on:
  - Direct local/Web Lab ports (http://127.0.0.1:8010/)
  - JupyterHub / Cole Web Lab reverse proxy (https://labs.cole.vn/gpu/<id>/proxy/8010/)

Enforces mandatory Clinical Disclaimer & zero AI-hype string lint.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from clinical_biomed_nlp.showcase.live_chat_engine import LiveClinicalChatEngine
from clinical_biomed_nlp.showcase.media_kit import CLINICAL_DISCLAIMER, FORBIDDEN_AI_HYPE_STRINGS


def render_live_chat_web_html() -> str:
    """Return the complete self-contained HTML/CSS/JS live clinical chat interface."""
    html_text = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Clinical Biomedical RAG — Live Audit Chat (Spec v2.1)</title>
<style>
  :root {{
    --bg:#0d1117; --panel:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e;
    --blue:#2f81f7; --green:#3fb950; --red:#f85149; --amber:#d29922; --purple:#a371f7;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); height:100vh; display:flex; flex-direction:column; }}
  .disclaimer {{ background:#3b1d1d; border-bottom:1px solid var(--red); color:#ffa198; padding:8px 16px; font-size:12px; font-weight:700; text-align:center; letter-spacing:0.4px; }}
  .layout {{ flex:1; display:grid; grid-template-columns:320px 1fr; min-height:0; }}
  .sidebar {{ background:var(--panel); border-right:1px solid var(--border); padding:16px; overflow-y:auto; display:flex; flex-direction:column; gap:12px; }}
  .sidebar h2 {{ margin:0; font-size:16px; color:#f0f6fc; }}
  .field label {{ display:block; font-size:12px; color:var(--muted); margin-bottom:4px; font-weight:600; }}
  .field select, .field textarea, .field input[type="number"], .field input[type="file"] {{
    width:100%; background:var(--bg); color:var(--text); border:1px solid var(--border); border-radius:6px; padding:7px 9px; font-size:13px;
  }}
  .field textarea {{ resize:vertical; min-height:68px; }}
  .row-inline {{ display:flex; align-items:center; justify-content:space-between; gap:8px; font-size:13px; }}
  .btn {{ background:var(--blue); color:#fff; border:none; border-radius:6px; padding:8px 12px; font-weight:600; cursor:pointer; font-size:13px; }}
  .btn:disabled {{ opacity:0.5; cursor:not-allowed; }}
  .btn.secondary {{ background:#21262d; border:1px solid var(--border); color:var(--text); }}
  .preset-list {{ display:flex; flex-direction:column; gap:6px; }}
  .preset-btn {{ text-align:left; background:#0d1117; border:1px solid var(--border); color:#c9d1d9; border-radius:6px; padding:7px 9px; font-size:12px; cursor:pointer; }}
  .preset-btn:hover {{ border-color:var(--blue); color:#fff; }}
  .status-box {{ background:var(--bg); border:1px solid var(--border); border-radius:6px; padding:9px; font-size:12px; color:var(--muted); line-height:1.5; }}
  .main {{ display:flex; flex-direction:column; min-height:0; }}
  .messages {{ flex:1; overflow-y:auto; padding:18px 22px; display:flex; flex-direction:column; gap:16px; }}
  .turn {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:14px 16px; }}
  .q-header {{ font-weight:700; font-size:14.5px; color:#f0f6fc; margin-bottom:10px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
  .reply-card {{ background:var(--bg); border:1px solid var(--border); border-radius:8px; padding:12px; }}
  .reply-card.aligned {{ border-left:4px solid var(--green); }}
  .reply-card.baseline {{ border-left:4px solid var(--amber); }}
  .reply-card.abstain {{ border-left:4px solid var(--purple); }}
  .badges {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:8px; }}
  .badge {{ font-size:11px; font-weight:700; padding:3px 7px; border-radius:999px; border:1px solid var(--border); }}
  .badge.ok {{ background:#12261e; color:#56d364; border-color:#238636; }}
  .badge.fail {{ background:#2d1618; color:#ff7b72; border-color:#da3633; }}
  .badge.abstain {{ background:#271c3a; color:#d2a8ff; border-color:#8957e5; }}
  .badge.info {{ background:#161f2e; color:#79c0ff; border-color:#1f6feb; }}
  .rationale {{ font-size:13.5px; line-height:1.55; margin:6px 0 8px; color:#e6edf3; }}
  .quote-box {{ background:#161b22; border-left:3px solid var(--blue); padding:6px 10px; font-size:12px; color:#c9d1d9; margin-top:6px; border-radius:4px; }}
  details {{ margin-top:8px; font-size:12px; color:var(--muted); }}
  details pre {{ background:#090c10; padding:8px; border-radius:6px; overflow-x:auto; color:#c9d1d9; white-space:pre-wrap; }}
  .composer {{ border-top:1px solid var(--border); background:var(--panel); padding:12px 18px; display:flex; gap:10px; align-items:flex-end; }}
  .composer textarea {{ flex:1; background:var(--bg); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:10px 12px; font-size:14px; resize:none; min-height:46px; max-height:140px; }}
</style>
</head>
<body>
  <div class="disclaimer">{CLINICAL_DISCLAIMER}</div>
  <div class="layout">
    <aside class="sidebar">
      <h2>Clinical RAG Audit Chat</h2>
      <div id="statusBox" class="status-box">Loading hardware &amp; checkpoints...</div>

      <div class="field">
        <label for="modeSelect">Interaction Mode</label>
        <select id="modeSelect">
          <option value="side_by_side">Side-by-Side (Base A0 vs Aligned)</option>
          <option value="single">Single Chat (Multi-Turn)</option>
        </select>
      </div>

      <div class="field">
        <label for="ckptSelect">Aligned Checkpoint</label>
        <select id="ckptSelect"></select>
      </div>

      <div class="row-inline">
        <label for="rerankCheck"><input id="rerankCheck" type="checkbox"/> Qwen3-Reranker-4B (A6)</label>
        <label>Top-K <input id="topKInput" type="number" min="1" max="10" value="4" style="width:54px"/></label>
      </div>

      <div class="field">
        <label for="customCtx">Custom Evidence Abstract (Optional — overrides retrieval)</label>
        <textarea id="customCtx" placeholder="Paste custom biomedical abstract here to test exact citation & abstention..."></textarea>
      </div>

      <div class="field">
        <label for="imgInput">Medical Image (Optional Track C VLM)</label>
        <input id="imgInput" type="file" accept="image/*"/>
      </div>

      <div class="field">
        <label>Showcase Pool Presets (Disjoint from Locked Test)</label>
        <div id="presetList" class="preset-list"></div>
      </div>

      <button class="btn secondary" id="resetBtn" type="button">Clear Conversation History</button>
    </aside>

    <main class="main">
      <div id="messages" class="messages">
        <div class="turn">
          <div class="q-header">READY — Enter a clinical question below or click a Showcase Pool preset</div>
          <div class="rationale" style="color:#8b949e">
            Every reply is checked live against retrieved biomedical abstracts using Spec v2.1 3-Tier Verification:
            (1) Exact Substring Citation Validity, (2) Claim Faithfulness &amp; Polarity Check, and (3) Calibrated Abstention Gate.
          </div>
        </div>
      </div>

      <form id="chatForm" class="composer">
        <textarea id="questionInput" placeholder="Ask a biomedical clinical question (e.g., Does dexamethasone reduce 28-day mortality in hospitalized COVID-19 patients on oxygen?)..."></textarea>
        <button id="sendBtn" class="btn" type="submit">Send</button>
      </form>
    </main>
  </div>

<script>
let selectedPresetDocs = null;

function esc(s) {{
  return String(s ?? '').replace(/[&<>"']/g, m => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[m]));
}}

function renderReplyCard(rep, cssClass, title) {{
  if (!rep) return '';
  const parsed = rep.parsed_output || {{}};
  const abstain = Boolean(rep.abstain_active);
  const t1 = rep.tier1_citation || {{}};
  const t2 = rep.tier2_faithfulness || {{}};
  const badges = [];

  badges.push(`<span class="badge info">${{esc(rep.latency_ms)}} ms</span>`);
  badges.push(rep.json_schema_valid
    ? '<span class="badge ok">JSON Schema OK</span>'
    : '<span class="badge fail">JSON Invalid</span>');

  if (abstain) {{
    badges.push('<span class="badge abstain">ABSTAIN SHIELD ACTIVE</span>');
  }} else if (t1.exact_all_valid === true) {{
    badges.push('<span class="badge ok">Tier-1 Exact Quote PASS</span>');
  }} else if (t1.exact_all_valid === false) {{
    badges.push('<span class="badge fail">Tier-1 Citation UNVERIFIED</span>');
  }}

  if (!abstain && t2.faithful === true) {{
    badges.push('<span class="badge ok">Tier-2 Faithful</span>');
  }} else if (!abstain && t2.faithful === false) {{
    badges.push('<span class="badge fail">Tier-2 Unsupported/Contradicted</span>');
  }}

  const verdict = parsed.verdict || parsed.answer_choice || 'RAW_RESPONSE';
  const rationale = parsed.clinical_rationale || rep.raw_text || '';
  const cites = (parsed.citations || []).map(c =>
    `<div class="quote-box"><strong>[${{esc(c.doc_id)}}]</strong> &ldquo;${{esc(c.verbatim_quote)}}&rdquo;</div>`
  ).join('');
  const gateNote = rep.abstention_gate_triggered
    ? `<div class="quote-box" style="border-left-color:#d29922">Calibrated Gate Override: ${{esc(rep.abstention_gate_reason)}}</div>`
    : '';

  return `
    <div class="reply-card ${{abstain ? 'abstain' : cssClass}}">
      <div style="font-weight:700;font-size:13px;margin-bottom:6px;">${{esc(title)}} &mdash; <code>${{esc(rep.model_label)}}</code></div>
      <div class="badges">${{badges.join('')}}</div>
      <div style="font-size:12.5px;color:#79c0ff;font-weight:700;">Verdict: ${{esc(verdict)}} ${{parsed.answer_choice ? '(' + esc(parsed.answer_choice) + ')' : ''}}</div>
      <div class="rationale">${{esc(rationale)}}</div>
      ${{cites}}
      ${{gateNote}}
      <details><summary>Raw JSON / Model Output</summary><pre>${{esc(rep.raw_text)}}</pre></details>
    </div>`;
}}

function appendTurn(turn) {{
  const box = document.getElementById('messages');
  const evHtml = (turn.evidence_docs || []).map(d =>
    `<div class="quote-box"><strong>[${{esc(d.doc_id)}}]</strong> (score: ${{esc(d.reranker_score ?? d.score)}})<br/>${{esc(d.text)}}</div>`
  ).join('');
  const bodyHtml = turn.mode === 'side_by_side'
    ? `<div class="grid2">
         ${{renderReplyCard(turn.baseline_reply, 'baseline', 'Baseline (A0 Zero-Shot)')}}
         ${{renderReplyCard(turn.primary_reply, 'aligned', 'Aligned System')}}
       </div>`
    : renderReplyCard(turn.primary_reply, 'aligned', 'Aligned System');

  const div = document.createElement('div');
  div.className = 'turn';
  div.innerHTML = `
    <div class="q-header">Q${{turn.turn_id}}: ${{esc(turn.question)}} ${{turn.has_image ? ' [Image Attached — Track C VLM]' : ''}}</div>
    ${{bodyHtml}}
    ${{evHtml ? `<details><summary>Retrieved Evidence (${{turn.evidence_docs.length}} abstracts)</summary>${{evHtml}}</details>` : ''}}
  `;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}}

async function loadStatus() {{
  const res = await fetch('./api/status');
  const data = await res.json();
  document.getElementById('statusBox').innerHTML =
    `<strong>Device:</strong> ${{esc(data.device)}}<br/>` +
    `<strong>VRAM:</strong> ${{esc(data.vram_allocated_gib)}} / ${{esc(data.vram_total_gib)}} GiB<br/>` +
    `<strong>Searchable Corpus:</strong> ${{esc(data.corpus_docs_searchable)}} docs`;

  const sel = document.getElementById('ckptSelect');
  sel.innerHTML = '';
  for (const c of data.available_checkpoints || []) {{
    const opt = document.createElement('option');
    opt.value = c.run_id;
    opt.textContent = `${{c.run_id}} (${{c.training_stage}})`;
    if (c.run_id === data.active_checkpoint) opt.selected = true;
    sel.appendChild(opt);
  }}

  const pList = document.getElementById('presetList');
  pList.innerHTML = '';
  for (const p of data.showcase_presets || []) {{
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'preset-btn';
    btn.textContent = p.label;
    btn.onclick = () => {{
      document.getElementById('questionInput').value = p.question;
      selectedPresetDocs = p.context_docs || null;
      document.getElementById('customCtx').value = '';
    }};
    pList.appendChild(btn);
  }}
}}

document.getElementById('chatForm').addEventListener('submit', async (e) => {{
  e.preventDefault();
  const qEl = document.getElementById('questionInput');
  const q = qEl.value.trim();
  if (!q) return;

  const sendBtn = document.getElementById('sendBtn');
  sendBtn.disabled = true;
  sendBtn.textContent = 'Running...';
  try {{
    const imgFile = document.getElementById('imgInput').files[0];
    let resp;
    if (imgFile) {{
      const fd = new FormData();
      fd.append('question', q);
      fd.append('mode', document.getElementById('modeSelect').value);
      fd.append('checkpoint_id', document.getElementById('ckptSelect').value);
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
      }};
      resp = await fetch('./api/chat', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify(payload),
      }});
    }}
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Inference request failed');
    appendTurn(data);
    qEl.value = '';
    selectedPresetDocs = null;
    document.getElementById('imgInput').value = '';
  }} catch (err) {{
    alert('Chat error: ' + err.message);
  }} finally {{
    sendBtn.disabled = false;
    sendBtn.textContent = 'Send';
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
    """Create FastAPI web application serving the Live Clinical RAG & VLM Chat UI."""
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # type: ignore
    from fastapi.responses import HTMLResponse  # type: ignore
    from pydantic import BaseModel, Field

    app = FastAPI(title="Clinical Biomedical RAG Live Audit Chat (Spec v2.1)")
    html_page = render_live_chat_web_html()

    class ChatRequest(BaseModel):
        question: str = Field(min_length=1)
        mode: str = "side_by_side"
        checkpoint_id: str | None = None
        top_k: int = Field(default=4, ge=1, le=10)
        use_reranker: bool = False
        custom_context_text: str | None = None
        preset_docs: list[dict[str, Any]] | None = None
        max_new_tokens: int = Field(default=320, ge=32, le=1024)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return html_page

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        return engine.status()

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
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/chat/image")
    async def api_chat_image(
        question: str = Form(...),
        mode: str = Form("single"),
        checkpoint_id: str | None = Form(None),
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
