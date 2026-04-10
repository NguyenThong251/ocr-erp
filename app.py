"""
ERP-oriented OCR service: PaddleOCR (PyPI) as document-ingestion HTTP API.

Dependencies: pip install -r erp_ocr_service/requirements-service.txt
             (install PaddlePaddle first — see README.md)

Run from project root (e.g. E:\\OCR) with venv activated:
  set PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
  uvicorn erp_ocr_service.app:app --host 127.0.0.1 --port 8765
"""
from __future__ import annotations

import os
import re
import tempfile
import threading
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

# One PaddleOCR instance per language (models differ); safe for concurrent reads after init.
_ocr_lock = threading.Lock()
_ocr_by_lang: dict[str, Any] = {}


def _get_device() -> str | None:
    d = os.environ.get("OCR_DEVICE")
    if d:
        return d
    return None


def _get_ocr_for_lang(lang: str):
    global _ocr_by_lang
    if lang in _ocr_by_lang:
        return _ocr_by_lang[lang]
    with _ocr_lock:
        if lang in _ocr_by_lang:
            return _ocr_by_lang[lang]
        from paddleocr import PaddleOCR

        kwargs: dict[str, Any] = {"lang": lang}
        dev = _get_device()
        if dev:
            kwargs["device"] = dev
        _ocr_by_lang[lang] = PaddleOCR(**kwargs)
    return _ocr_by_lang[lang]


def _serialize_page(res: dict) -> dict[str, Any]:
    texts = list(res.get("rec_texts") or [])
    scores = res.get("rec_scores")
    if scores is not None:
        scores = [float(s) for s in np.asarray(scores).flatten()]
    else:
        scores = []
    boxes = res.get("rec_boxes")
    if boxes is not None:
        boxes = np.asarray(boxes).tolist()
    else:
        boxes = [None] * len(texts)
    lines = []
    for i, t in enumerate(texts):
        s = scores[i] if i < len(scores) else None
        b = boxes[i] if i < len(boxes) else None
        lines.append({"text": t, "score": s, "box": b})
    return {
        "page_index": int(res.get("page_index", 0)),
        "lines": lines,
    }


def _erp_hints(full_text: str, lines: list[str]) -> dict[str, Any]:
    """Lightweight demo extractors — real ERP would use rules, templates, or LLM."""
    hints: dict[str, Any] = {
        "emails": [],
        "phones": [],
        "amount_like": [],
        "keywords_hit": [],
    }
    emails = set(re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", full_text))
    hints["emails"] = sorted(emails)
    phones = set(
        re.findall(
            r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{2,4}\)?[-.\s]?)?\d{3}[-.\s]?\d{3,4}",
            full_text,
        )
    )
    hints["phones"] = sorted(p for p in phones if len(re.sub(r"\D", "", p)) >= 8)[:10]
    for m in re.finditer(
        r"(?<![\d,])(?:\d{1,3}(?:[.,]\d{3})+|\d+)(?:[.,]\d{2})(?!\d)", full_text
    ):
        hints["amount_like"].append(m.group(0))
    hints["amount_like"] = hints["amount_like"][:15]

    keywords = [
        "invoice",
        "total",
        "vat",
        "tax",
        "po",
        "purchase",
        "delivery",
        "receipt",
        "payment",
        "curriculum",
    ]
    low = full_text.lower()
    for kw in keywords:
        if kw in low:
            hints["keywords_hit"].append(kw)
    hints["suggested_module"] = (
        "AP/Procurement (invoice-like)"
        if any(k in hints["keywords_hit"] for k in ("invoice", "vat", "tax", "po"))
        else "DMS / Master data (generic document)"
    )
    return hints


@asynccontextmanager
async def lifespan(_: FastAPI):
    if os.environ.get("OCR_PRELOAD", "").lower() in ("1", "true", "yes"):
        _get_ocr_for_lang(os.environ.get("OCR_DEFAULT_LANG", "en"))
    yield


app = FastAPI(title="ERP Document OCR Service", version="0.1.0", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(ERP_UI_HTML)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "erp-ocr-demo"}


@app.post("/api/ocr")
async def ocr_document(
    file: UploadFile = File(...),
    document_type: str = Form("generic"),
    lang: str = Form("en"),
):
    name = file.filename or "upload"
    suffix = os.path.splitext(name)[1].lower()
    if suffix not in (".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"):
        raise HTTPException(
            400, detail="Unsupported type. Use PDF or common image formats."
        )
    raw = await file.read()
    if len(raw) > 40 * 1024 * 1024:
        raise HTTPException(400, detail="File too large (max 40 MB for demo).")

    try:
        ocr = _get_ocr_for_lang(lang)
    except Exception as e:
        raise HTTPException(503, detail=f"OCR engine unavailable: {e}") from e

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name

    try:
        results = ocr.predict(tmp_path)
    except Exception as e:
        raise HTTPException(500, detail=f"OCR failed: {e}") from e
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    pages = []
    all_lines: list[str] = []
    for r in results:
        data = dict(r)
        pages.append(_serialize_page(data))
        for t in data.get("rec_texts") or []:
            all_lines.append(str(t))
    full_text = "\n".join(all_lines)
    n_lines = sum(len(p["lines"]) for p in pages)
    scores = [
        ln["score"] for p in pages for ln in p["lines"] if ln["score"] is not None
    ]
    avg_conf = sum(scores) / len(scores) if scores else None

    payload = {
        "document_type": document_type,
        "filename": name,
        "erp_context": {
            "batch_id": None,
            "suggested_workflow": "Attach OCR result to supplier invoice / goods receipt / candidate CV",
            "hints": _erp_hints(full_text, all_lines),
        },
        "summary": {
            "pages": len(pages),
            "lines": n_lines,
            "avg_confidence": round(avg_conf, 4) if avg_conf is not None else None,
        },
        "pages": pages,
        "full_text": full_text,
    }
    return JSONResponse(payload)


ERP_UI_HTML = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>ERP · Dịch vụ OCR chứng từ</title>
  <style>
    :root {
      --bg: #0f1419;
      --panel: #1a2332;
      --border: #2d3a4f;
      --text: #e7ecf3;
      --muted: #8b9bb4;
      --accent: #3b82f6;
      --ok: #22c55e;
    }
    * { box-sizing: border-box; }
    body {
      font-family: "Segoe UI", system-ui, sans-serif;
      background: var(--bg);
      color: var(--text);
      margin: 0;
      min-height: 100vh;
      line-height: 1.5;
    }
    .wrap { max-width: 1100px; margin: 0 auto; padding: 1.5rem; }
    header {
      border-bottom: 1px solid var(--border);
      padding-bottom: 1rem;
      margin-bottom: 1.5rem;
    }
    h1 { font-size: 1.35rem; font-weight: 600; margin: 0 0 0.25rem 0; }
    .sub { color: var(--muted); font-size: 0.9rem; }
    .grid { display: grid; gap: 1rem; grid-template-columns: 340px 1fr; }
    @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1rem 1.1rem;
    }
    label { display: block; font-size: 0.8rem; color: var(--muted); margin-bottom: 0.35rem; }
    select, input[type=file] {
      width: 100%;
      padding: 0.5rem;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: #0d1218;
      color: var(--text);
    }
    button {
      margin-top: 0.75rem;
      width: 100%;
      padding: 0.65rem 1rem;
      border: none;
      border-radius: 8px;
      background: var(--accent);
      color: white;
      font-weight: 600;
      cursor: pointer;
    }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .badge {
      display: inline-block;
      font-size: 0.75rem;
      padding: 0.2rem 0.5rem;
      border-radius: 4px;
      background: #1e3a2f;
      color: var(--ok);
      margin-right: 0.35rem;
    }
    .metrics { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.75rem 0; }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.82rem;
    }
    th, td { border-bottom: 1px solid var(--border); padding: 0.45rem 0.35rem; text-align: left; }
    th { color: var(--muted); font-weight: 500; }
    tr:hover td { background: rgba(59,130,246,0.06); }
    .score { color: var(--ok); font-variant-numeric: tabular-nums; }
    pre.raw {
      white-space: pre-wrap;
      word-break: break-word;
      background: #0d1218;
      padding: 0.75rem;
      border-radius: 8px;
      font-size: 0.8rem;
      max-height: 220px;
      overflow: auto;
      border: 1px solid var(--border);
    }
    .err { color: #f87171; font-size: 0.9rem; margin-top: 0.5rem; }
    .hint-box { font-size: 0.85rem; color: var(--muted); }
    .hint-box strong { color: #93c5fd; }
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>ERP · Dịch vụ nhận dạng chứng từ</h1>
      <p class="sub">
        Demo microservice: module upload (như cổng nhập kho / kế toán / nhân sự) gọi PaddleOCR qua REST API <code>/api/ocr</code>.
        Hệ thật sẽ map JSON vào đơn hàng, hóa đơn, hồ sơ ứng viên, v.v.
      </p>
    </header>
    <div class="grid">
      <div class="card">
        <label>Loại chứng từ (metadata ERP)</label>
        <select id="docType">
          <option value="supplier_invoice">Hóa đơn NCC</option>
          <option value="goods_receipt">Phiếu nhập kho</option>
          <option value="delivery_note">Phiếu giao hàng</option>
          <option value="hr_cv">Hồ sơ / CV</option>
          <option value="generic">Chứng từ chung</option>
        </select>
        <label style="margin-top:0.75rem">Ngôn ngữ OCR</label>
        <select id="lang">
          <option value="en">English (en)</option>
          <option value="vi">Tiếng Việt (vi)</option>
          <option value="ch">中文 (ch)</option>
        </select>
        <label style="margin-top:0.75rem">Tệp PDF / ảnh</label>
        <input type="file" id="file" accept=".pdf,.png,.jpg,.jpeg,.bmp,.webp"/>
        <button id="run" type="button">Chạy OCR (gọi service)</button>
        <p class="hint-box" style="margin-top:1rem;">
          <strong>Tích hợp ERP:</strong> Ứng dụng ERP (SAP B1, Odoo, nội bộ…) gửi multipart tới cùng endpoint hoặc gọi worker queue;
          kết quả JSON đổ vào màn hình matching / nhập liệu.
        </p>
        <div id="error" class="err"></div>
      </div>
      <div class="card">
        <div id="empty" class="hint-box">Chưa có kết quả. Chọn file và bấm chạy.</div>
        <div id="out" style="display:none">
          <div class="metrics" id="metrics"></div>
          <p class="hint-box" id="hints"></p>
          <h2 style="font-size:0.95rem;margin:1rem 0 0.5rem 0;">Chi tiết từng dòng (đưa vào grid ERP)</h2>
          <div style="overflow:auto; max-height:340px;">
            <table><thead><tr><th>#</th><th>Trang</th><th>Nội dung</th><th>Độ tin cậy</th></tr></thead><tbody id="tbody"></tbody></table>
          </div>
          <h2 style="font-size:0.95rem;margin:1rem 0 0.5rem 0;">Toàn văn (copy sang ERP)</h2>
          <pre class="raw" id="raw"></pre>
        </div>
      </div>
    </div>
  </div>
  <script>
    const $ = (id) => document.getElementById(id);
    $('run').onclick = async () => {
      $('error').textContent = '';
      const f = $('file').files[0];
      if (!f) { $('error').textContent = 'Chọn file.'; return; }
      $('run').disabled = true;
      const fd = new FormData();
      fd.append('file', f);
      fd.append('document_type', $('docType').value);
      fd.append('lang', $('lang').value);
      try {
        const r = await fetch('/api/ocr', { method: 'POST', body: fd });
        const j = await r.json();
        if (!r.ok) {
          const d = j.detail;
          throw new Error(typeof d === 'string' ? d : JSON.stringify(d));
        }
        $('empty').style.display = 'none';
        $('out').style.display = 'block';
        const s = j.summary;
        $('metrics').innerHTML =
          '<span class="badge">' + j.document_type + '</span>' +
          '<span class="badge">' + s.pages + ' trang</span>' +
          '<span class="badge">' + s.lines + ' dòng</span>' +
          (s.avg_confidence != null ? '<span class="badge">avg ' + s.avg_confidence + '</span>' : '');
        const h = j.erp_context && j.erp_context.hints;
        $('hints').innerHTML = h
          ? '<strong>Gợi ý:</strong> ' + h.suggested_module + '<br>' +
            (h.emails.length ? 'Email: ' + h.emails.join(', ') + '<br>' : '') +
            (h.phones.length ? 'SĐT: ' + h.phones.join(', ') + '<br>' : '') +
            (h.keywords_hit.length ? 'Từ khóa: ' + h.keywords_hit.join(', ') : '')
          : '';
        let n = 1, rows = '';
        for (const p of j.pages) {
          for (const ln of p.lines) {
            rows += '<tr><td>' + (n++) + '</td><td>' + p.page_index + '</td><td>' +
              escapeHtml(ln.text) + '</td><td class="score">' +
              (ln.score != null ? ln.score.toFixed(3) : '') + '</td></tr>';
          }
        }
        $('tbody').innerHTML = rows;
        $('raw').textContent = j.full_text;
      } catch (e) {
        $('error').textContent = e.message || String(e);
      } finally {
        $('run').disabled = false;
      }
    };
    function escapeHtml(s) {
      const d = document.createElement('div');
      d.textContent = s;
      return d.innerHTML;
    }
  </script>
</body>
</html>
"""
