"""Case catalog listing and custom log upload routes."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Query, Request

from backend.api.context import APIError, AppContext, MAX_UPLOAD_BYTES
from backend.schemas import CaseSummary

router = APIRouter()
ALLOWED_UPLOAD_EXTENSIONS = {".log", ".txt", ".jsonl", ".csv"}


def _ctx(request: Request) -> AppContext:
    return request.app.state.ctx


@router.get("/cases", response_model=list[CaseSummary])
def list_cases(
    request: Request,
    kind: str = Query(default="all", description="Filter by kind: all | real | scenario | upload"),
) -> list[CaseSummary]:
    return _ctx(request).list_cases(kind=kind)


@router.post("/cases/upload", response_model=CaseSummary, status_code=201)
async def upload_case(request: Request) -> CaseSummary:
    """Accept JSON `{title, raw_text}` (<=5 MB) OR multipart `.log`/`.txt`/`.jsonl`/`.csv` upload."""
    ctx = _ctx(request)
    content_type = request.headers.get("content-type", "").lower()

    if "application/json" in content_type:
        try:
            payload = await request.json()
        except Exception as exc:
            raise APIError(400, "INVALID_JSON", "Malformed JSON upload payload.", str(exc)) from exc
        if not isinstance(payload, dict):
            raise APIError(400, "INVALID_PAYLOAD", "JSON body must be an object with 'title' and 'raw_text'.")
        title = str(payload.get("title") or "").strip()
        raw_text = str(payload.get("raw_text") or "")
        filename = str(payload.get("filename") or f"{title or 'upload'}.log")
        return ctx.ingest_upload(title=title, raw_text=raw_text, filename=filename)

    if "multipart/form-data" in content_type:
        form = await request.form()
        uploaded = form.get("file")
        if uploaded is None or not hasattr(uploaded, "read"):
            raise APIError(400, "MISSING_FILE", "Multipart upload must include a 'file' field.")
        filename = str(getattr(uploaded, "filename", None) or "upload.log")
        ext = Path(filename).suffix.lower()
        if ext and ext not in ALLOWED_UPLOAD_EXTENSIONS:
            raise APIError(
                400,
                "UNSUPPORTED_FILE_TYPE",
                f"Unsupported file extension '{ext}'.",
                f"Allowed extensions: {sorted(ALLOWED_UPLOAD_EXTENSIONS)}",
            )
        raw_bytes = await uploaded.read()
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise APIError(
                413,
                "UPLOAD_TOO_LARGE",
                f"Uploaded file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
            )
        raw_text = raw_bytes.decode("utf-8", errors="replace")
        title = str(form.get("title") or Path(filename).stem).strip()
        return ctx.ingest_upload(title=title, raw_text=raw_text, filename=filename)

    raise APIError(
        400,
        "UNSUPPORTED_CONTENT_TYPE",
        "Use application/json ({title, raw_text}) or multipart/form-data (file).",
    )
