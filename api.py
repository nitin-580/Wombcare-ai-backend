"""
FastAPI backend
================
POST /analyze   – one-shot analysis (image or video + query)
POST /chat      – follow-up turn on an existing session
GET  /session/{sid}/citations – return RAG citations for a session
GET  /health    – liveness probe
"""

from __future__ import annotations

import os
import tempfile
import uuid
from typing import Optional

from dotenv import load_dotenv
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse

from excel_logger import append_analysis_row
from pipeline1_ingestion import IMAGE_EXTS, VIDEO_EXTS, ingest_image, ingest_video
from pipeline2_rag import retrieve
from pipeline3_fusion import extract_cited_excerpts, run_aman_pipeline, run_inference
from fastapi.staticfiles import StaticFiles
from pathlib import Path

load_dotenv()

app = FastAPI(title="Ultrasound AI API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory session store (swap for Redis in production) ─────────────────
# { session_id: { "history": [...], "rag_chunks": [...] } }
_sessions: dict[str, dict] = {}

DEFAULT_K_FRAMES = int(os.getenv("DEFAULT_K_FRAMES", "8"))


def _ingest_upload(upload: UploadFile, k: int, media_id: str | None = None) -> list:
    ext = os.path.splitext(upload.filename or "")[1].lower()
    if ext in IMAGE_EXTS:
        return ingest_image(upload.file.read(), media_id=media_id, source_name=upload.filename)
    if ext in VIDEO_EXTS:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(upload.file.read())
            tmp_path = tmp.name
        try:
            return ingest_video(tmp_path, k=k, media_id=media_id, source_name=upload.filename)
        finally:
            os.remove(tmp_path)
    raise HTTPException(400, f"Unsupported file type: {ext}")


def _ingest_uploads(uploads: list[UploadFile], k: int) -> list:
    """Ingest one or more image/video uploads with sequential IMG-XX / CLIP-XX IDs."""
    all_frames = []
    img_idx = 0
    clip_idx = 0
    for up in uploads:
        if not up or not up.filename:
            continue
        ext = os.path.splitext(up.filename)[1].lower()
        if ext in IMAGE_EXTS:
            img_idx += 1
            media_id = f"IMG-{img_idx:02d}"
        elif ext in VIDEO_EXTS:
            clip_idx += 1
            media_id = f"CLIP-{clip_idx:02d}"
        else:
            raise HTTPException(400, f"Unsupported file type: {ext}")
        all_frames.extend(_ingest_upload(up, k=k, media_id=media_id))
    return all_frames


# ── Endpoints ──────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze(
    files: list[UploadFile]     = File(default=[], description="One or more ultrasound scans or cine-loop videos"),
    file: Optional[UploadFile]  = File(None, description="Optional single scan (.png) or sweep (.mp4)"),
    query: str                  = Form(
        "Perform a routine second-trimester fetal cardiac screening assessment across all submitted views.",
        description="Clinical consultation query",
    ),
    gestational_age: str        = Form("", description="Optional gestational age (e.g., 21w 3d)"),
    view_hints: str             = Form("", description="Optional comma-separated view hints (e.g., LVOT or 4CV,LVOT)"),
    request_id: str             = Form("", description="Optional client request UUID to prevent duplicate logging"),
    k: int                      = Form(DEFAULT_K_FRAMES, description="Keyframes per video"),
):
    """
    Full 3-stage Aman fetal cardiac pipeline:
      1. Multi-image/video ingestion (numbered IMG-01 / CLIP-01)
      2. Hybrid RAG retrieval (`rag-only`)
      3. Request 1 (Identify views) -> Request 2 (Assess 68 questions + alert rules) -> Request 3 (Draft report)
    """
    uploads = [u for u in files if u and u.filename]
    if file and file.filename:
        uploads.append(file)

    parsed_hints = [h.strip().upper() for h in view_hints.split(",") if h.strip()]
    print(f"[Analyze] Request received: {len(uploads)} file(s), ga='{gestational_age}', hints={parsed_hints}", flush=True)
    try:
        frames = _ingest_uploads(uploads, k)
        print(f"[Analyze] Ingested {len(frames)} frame(s). Querying RAG...", flush=True)
        rag_query = f"{query} {gestational_age} {' '.join(parsed_hints)} fetal cardiac screening ISUOG situs 4CV LVOT RVOT 3VV 3VT".strip()
        rag_chunks = retrieve(rag_query)

        result = run_aman_pipeline(
            frames=frames,
            user_query=query,
            rag_chunks=rag_chunks,
            gestational_age=gestational_age,
            view_hints=parsed_hints,
        )
    except HTTPException:
        raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, f"Analysis pipeline error: {exc}") from exc
    answer = result["report"]
    direct_report = result.get("direct_report", answer)
    effective_rag_chunks = result.get("rag_chunks") or rag_chunks
    is_video = result["has_cardiac_video"]
    citations = extract_cited_excerpts(effective_rag_chunks, result["ref_citations"])

    excel_status = append_analysis_row(
        image_names=[u.filename for u in uploads if u and u.filename],
        direct_report=direct_report,
        raw_model2_rows=result.get("raw_model2_rows", []),
        request_id=request_id,
    )
    print(f"[Excel] {excel_status}", flush=True)

    sid = str(uuid.uuid4())
    _sessions[sid] = {
        "history": [
            {"role": "user",      "content": query},
            {"role": "assistant", "content": answer},
        ],
        "rag_chunks": effective_rag_chunks,
        "ref_citations": result["ref_citations"],
        "view_map": result["view_map"],
        "assessments": result["assessments"],
        "red_flags": result["red_flags"],
        "summary_counts": result["summary_counts"],
        "frames": frames,
    }

    return {
        "session_id": sid,
        "direct_report": direct_report,
        "answer": answer,
        "excel_status": excel_status,
        "triage_status": result["triage_status"],
        "summary_counts": result["summary_counts"],
        "red_flags": result["red_flags"],
        "view_map": result["view_map"],
        "assessments": result["assessments"],
        "has_cardiac_video": is_video,
        "citations": citations,
        "rag_chunks": effective_rag_chunks,
        "system_prompts": result.get("system_prompts", {}),
        "raw_responses": result.get("raw_responses", {}),
        "frame_count": len(frames),
        "media_count": len(uploads),
        "is_video": is_video,
    }


@app.post("/chat")
async def chat(
    session_id: str            = Form(...),
    follow_up: str             = Form(..., description="Follow-up question"),
    file: Optional[UploadFile] = File(None, description="Optional new scan"),
    k: int                     = Form(DEFAULT_K_FRAMES),
):
    """
    Continue a conversation started by /analyze.
    Re-uses the cached RAG chunks and ultrasound frames from that session.
    Optionally accepts a new scan for comparison.
    """
    session = _sessions.get(session_id)
    if not session:
        raise HTTPException(404, "Session not found. Call /analyze first.")

    # Retrieve relevant RAG chunks for follow-up and merge with session chunks
    new_chunks = retrieve(follow_up)
    existing_chunks = session.get("rag_chunks", [])
    for c in new_chunks:
        if c not in existing_chunks:
            existing_chunks.append(c)
    rag_chunks = existing_chunks
    session["rag_chunks"] = rag_chunks
    history = session["history"]

    if file and file.filename:
        frames = _ingest_upload(file, k, media_id="FOLLOWUP-01")
        session["frames"] = frames
    else:
        frames = session.get("frames", [])

    answer = run_inference(frames, follow_up, rag_chunks, history, session_context=session)

    session["history"].append({"role": "user",      "content": follow_up})
    session["history"].append({"role": "assistant",  "content": answer})

    return {
        "session_id": session_id,
        "answer": answer,
        "citations": extract_cited_excerpts(rag_chunks, session.get("ref_citations")),
    }


@app.get("/session/{session_id}/citations")
def get_citations(session_id: str):
    session = _sessions.get(session_id)
    if not session:
        raise HTTPException(404, "Session not found.")
    return {"citations": extract_cited_excerpts(session["rag_chunks"], session.get("ref_citations"))}


@app.delete("/session/{session_id}")
def clear_session(session_id: str):
    import gc
    _sessions.pop(session_id, None)
    gc.collect()
    return {"cleared": session_id}


@app.post("/reset")
def reset_server_state(session_id: str = Form("")):
    """Clear previous session data (frames, history, RAG chunks, assessments) from server memory."""
    import gc
    cleared_count = len(_sessions)
    if session_id and session_id in _sessions:
        _sessions.pop(session_id, None)
    _sessions.clear()
    gc.collect()
    print(f"[Reset] Cleared {cleared_count} server session(s).", flush=True)
    return {"status": "cleared", "cleared_sessions": cleared_count}


def _pdf_report_enabled() -> bool:
    return os.getenv("ENABLE_PDF_REPORT", "").strip().lower() in {"1", "true", "yes", "on"}


@app.get("/pdf-report/status")
def pdf_report_status():
    """Report whether local feature-flagged PDF export is enabled."""
    return {"enabled": _pdf_report_enabled()}


@app.post("/export/pdf")
def export_pdf_report(payload: dict = Body(...)):
    """
    Decoupled, feature-flagged PDF report export.
    Consumes existing `/analyze` JSON (or `{session_id, analysis}`) without
    modifying inference, prompts, or `/analyze` payloads.
    """
    if not _pdf_report_enabled():
        raise HTTPException(404, "PDF report export is disabled.")

    from pdf_report import generate_fetal_heart_pdf

    analysis_data = payload.get("analysis") if isinstance(payload.get("analysis"), dict) else payload
    session_id = str(payload.get("session_id") or "").strip()
    if (not analysis_data or (set(analysis_data.keys()) <= {"session_id"})) and session_id:
        session = _sessions.get(session_id)
        if not session:
            raise HTTPException(404, "Session not found.")
        analysis_data = {
            "session_id": session_id,
            "answer": session["history"][-1]["content"] if session.get("history") else "",
            "assessments": session.get("assessments", []),
            "red_flags": session.get("red_flags", []),
            "view_map": session.get("view_map", {}),
            "has_cardiac_video": bool((session.get("view_map") or {}).get("has_cardiac_video", False)),
            "triage_status": "RED_FLAG" if session.get("red_flags") else "INDETERMINATE",
        }

    if not isinstance(analysis_data, dict) or not analysis_data:
        raise HTTPException(400, "Missing analysis JSON payload for PDF export.")

    pdf_bytes = generate_fetal_heart_pdf(analysis_data)
    short_id = (session_id or str(analysis_data.get("session_id") or "report"))[:8]
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="wombcare_fetal_heart_{short_id}.pdf"'
        },
    )


# ── Mount Frontend Static Web Directory ────────────────────────────────────
FRONTEND_DIR = Path(__file__).parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

