"""
Excel Auto-Logger for `Model sheet for output.xlsx`
====================================================
Automatically appends one row per report generation into:
  `D:\\internship project\\full pipeline claude\\Model sheet for output.xlsx`

Column mapping:
  - `Image ID`:        original uploaded filename(s) with extension
  - `Model 1 output`:  complete raw direct SYSTEM_PROMPT response (unmodified)
  - `Model_2_O_1` .. `Model_2_O_68`: complete unmodified raw JSON object returned
    by Model 2 for each of the 68 canonical questions (`S01`–`D07`); if any
    question response is missing, its cell is left empty without shifting columns.

If `Model sheet for output.xlsx` is temporarily locked (e.g., open in Microsoft Excel),
the row is persisted to `.pending_excel_rows.jsonl` and a background worker
automatically flushes it into the Excel workbook as soon as the file lock clears.
"""

from __future__ import annotations

import json
import threading
import time
import zipfile
from collections import deque
from pathlib import Path
from typing import Any, Optional

import openpyxl

from aman_config import load_reference_data

BASE_DIR = Path(__file__).parent.resolve()
EXCEL_PATH = BASE_DIR / "Model sheet for output.xlsx"
PENDING_PATH = BASE_DIR / ".pending_excel_rows.jsonl"

_EXCEL_LOCK = threading.Lock()
_LOGGED_REQUEST_IDS: set[str] = set()
_LOGGED_REQUEST_ORDER: deque[str] = deque(maxlen=500)
_FLUSH_THREAD_STARTED = False


def _canonical_question_codes() -> list[str]:
    """Return all 68 canonical question codes in order (`S01` .. `D07`)."""
    refs = load_reference_data().get("references", {})
    return [entry.get("question_code", "") for entry in refs.values() if entry.get("question_code")]


def _find_target_worksheet(wb: openpyxl.Workbook):
    """
    Inspect the workbook and locate the worksheet containing `Image ID`,
    `Model 1 output`, and `Model_2_O_1`..`Model_2_O_68`.
    """
    for name in wb.sheetnames:
        ws = wb[name]
        row1 = [str(ws.cell(row=1, column=c).value or "").strip() for c in range(1, ws.max_column + 1)]
        if "Image ID" in row1 and "Model_2_O_1" in row1:
            return ws
    return wb.active


def _find_next_empty_row(ws) -> int:
    """Return the first row index after the last row containing any non-empty cell."""
    for r in range(ws.max_row, 1, -1):
        if any(ws.cell(row=r, column=c).value not in (None, "") for c in range(1, ws.max_column + 1)):
            return r + 1
    return 2


def _ensure_workbook(path: Path) -> openpyxl.Workbook:
    """Load existing workbook or initialize one if missing."""
    if path.exists():
        return openpyxl.load_workbook(path)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    headers = ["Image ID", "Model 1 output"] + [f"Model_2_O_{i}" for i in range(1, 69)]
    ws.append(headers)
    return wb


def _record_request_id(request_id: str) -> None:
    if len(_LOGGED_REQUEST_ORDER) == _LOGGED_REQUEST_ORDER.maxlen:
        oldest = _LOGGED_REQUEST_ORDER.popleft()
        _LOGGED_REQUEST_IDS.discard(oldest)
    _LOGGED_REQUEST_ORDER.append(request_id)
    _LOGGED_REQUEST_IDS.add(request_id)


def _build_column_values(
    image_names: list[str],
    direct_report: str,
    raw_model2_rows: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]]:
    image_id = ", ".join(n for n in image_names if n) or "text_only_query"
    codes = _canonical_question_codes()

    by_code: dict[str, list[dict[str, Any]]] = {}
    for item in (raw_model2_rows or []):
        if not isinstance(item, dict):
            continue
        c = str(item.get("question_code", "")).strip().upper()
        if c:
            by_code.setdefault(c, []).append(item)

    col_values: dict[str, Any] = {
        "Image ID": image_id,
        "Model 1 output": direct_report if direct_report is not None else "",
    }
    for idx, q_code in enumerate(codes, start=1):
        col_name = f"Model_2_O_{idx}"
        raw_matches = by_code.get(q_code)
        if not raw_matches:
            col_values[col_name] = None
        elif len(raw_matches) == 1:
            col_values[col_name] = json.dumps(raw_matches[0], ensure_ascii=False)
        else:
            col_values[col_name] = json.dumps(raw_matches, ensure_ascii=False)

    return image_id, col_values


def _write_rows_to_workbook(excel_path: Path, row_dicts: list[dict[str, Any]]) -> int:
    """Append one or more `col_values` dicts to the workbook and save. Returns last written row."""
    wb = _ensure_workbook(excel_path)
    ws = _find_target_worksheet(wb)

    headers = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
    if not any(headers):
        headers = ["Image ID", "Model 1 output"] + [f"Model_2_O_{i}" for i in range(1, 69)]
        for c_idx, h in enumerate(headers, start=1):
            ws.cell(row=1, column=c_idx, value=h)

    next_row = _find_next_empty_row(ws)
    last_row = next_row
    for col_values in row_dicts:
        for c_idx, h in enumerate(headers, start=1):
            header_key = str(h).strip() if h is not None else ""
            if not header_key:
                continue
            val = col_values.get(header_key)
            if val is not None:
                ws.cell(row=next_row, column=c_idx, value=val)
        last_row = next_row
        next_row += 1

    wb.save(excel_path)
    return last_row


def _load_pending_items(pending_path: Path = PENDING_PATH) -> list[dict[str, Any]]:
    if not pending_path.exists():
        return []
    items: list[dict[str, Any]] = []
    with open(pending_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    items.append(json.loads(line))
                except Exception:
                    pass
    return items


def _enqueue_pending_item(item: dict[str, Any], pending_path: Path = PENDING_PATH) -> None:
    with open(pending_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def flush_pending_rows(
    excel_path: Path = EXCEL_PATH,
    pending_path: Path = PENDING_PATH,
) -> int:
    """Flush any queued rows into the Excel file. Returns count of flushed rows."""
    with _EXCEL_LOCK:
        pending = _load_pending_items(pending_path)
        if not pending:
            return 0
        row_dicts = [p["col_values"] for p in pending if isinstance(p.get("col_values"), dict)]
        if not row_dicts:
            pending_path.unlink(missing_ok=True)
            return 0
        _write_rows_to_workbook(excel_path, row_dicts)
        pending_path.unlink(missing_ok=True)
        print(f"[Excel] Flushed {len(row_dicts)} queued row(s) into {excel_path.name}.", flush=True)
        return len(row_dicts)


def _start_flush_worker() -> None:
    global _FLUSH_THREAD_STARTED
    if _FLUSH_THREAD_STARTED:
        return
    _FLUSH_THREAD_STARTED = True

    def _worker() -> None:
        while True:
            time.sleep(3)
            try:
                if PENDING_PATH.exists():
                    flush_pending_rows()
            except PermissionError:
                pass
            except Exception as exc:
                print(f"[Excel] Pending flush retry error: {exc}", flush=True)

    t = threading.Thread(target=_worker, daemon=True, name="excel-pending-flusher")
    t.start()


def append_analysis_row(
    image_names: list[str],
    direct_report: str,
    raw_model2_rows: list[dict[str, Any]],
    request_id: Optional[str] = None,
    excel_path: Path = EXCEL_PATH,
    pending_path: Path = PENDING_PATH,
) -> dict[str, Any]:
    """
    Append one combined analysis row to `Model sheet for output.xlsx`.
    Leaves missing Model 2 question cells empty (`None`) without shifting columns.
    If the Excel workbook is open/locked, queues the row and auto-flushes when unlocked.
    """
    image_id, col_values = _build_column_values(image_names, direct_report, raw_model2_rows)
    clean_req_id = (request_id or "").strip()

    with _EXCEL_LOCK:
        if clean_req_id and clean_req_id in _LOGGED_REQUEST_IDS:
            return {
                "saved": False,
                "queued": False,
                "duplicate_skipped": True,
                "row_number": None,
                "image_id": image_id,
                "file": excel_path.name,
                "error": "Duplicate submission ignored.",
            }

        pending = _load_pending_items(pending_path)
        pending_dicts = [p["col_values"] for p in pending if isinstance(p.get("col_values"), dict)]

        try:
            last_row = _write_rows_to_workbook(excel_path, pending_dicts + [col_values])
            if pending_path.exists():
                pending_path.unlink(missing_ok=True)
            if clean_req_id:
                _record_request_id(clean_req_id)

            return {
                "saved": True,
                "queued": False,
                "duplicate_skipped": False,
                "row_number": last_row,
                "image_id": image_id,
                "file": excel_path.name,
                "error": None,
            }
        except PermissionError:
            _enqueue_pending_item({"image_id": image_id, "col_values": col_values}, pending_path=pending_path)
            if clean_req_id:
                _record_request_id(clean_req_id)
            _start_flush_worker()
            return {
                "saved": False,
                "queued": True,
                "duplicate_skipped": False,
                "row_number": None,
                "image_id": image_id,
                "file": excel_path.name,
                "error": (
                    f"'{excel_path.name}' is currently open in Excel. "
                    "Your row has been queued and will auto-save as soon as you close Excel."
                ),
            }
        except (OSError, zipfile.BadZipFile) as exc:
            return {
                "saved": False,
                "queued": False,
                "duplicate_skipped": False,
                "row_number": None,
                "image_id": image_id,
                "file": excel_path.name,
                "error": f"Excel file access error: {exc}",
            }
        except Exception as exc:
            return {
                "saved": False,
                "queued": False,
                "duplicate_skipped": False,
                "row_number": None,
                "image_id": image_id,
                "file": excel_path.name,
                "error": str(exc),
            }
