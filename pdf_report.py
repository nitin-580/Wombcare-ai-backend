"""
Decoupled Fetal Heart Ultrasound PDF Report Generator
====================================================
Consumes the existing `/analyze` JSON output (or mock/structured JSON) and renders
a clean, single-page HTML + CSS report to PDF via headless Chromium/Playwright,
replicating the exact visual styling of `Wombcare_Fetal_Heart_USG_Report_Format.pdf`.

Gated behind `ENABLE_PDF_REPORT=true` so production behavior remains untouched
until explicitly enabled.
"""

from __future__ import annotations

import base64
import html
import os
import re
from pathlib import Path
from typing import Any, Optional

from playwright.sync_api import sync_playwright

BASE_DIR = Path(__file__).parent.resolve()
LOGO_CANDIDATES = (
    BASE_DIR / "logo.png",
    BASE_DIR / "frontend" / "logo.png",
    BASE_DIR / "static" / "logo.png",
)
CHROME_CANDIDATES = (
    os.getenv("CHROMIUM_EXECUTABLE_PATH", "").strip(),
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
)


def is_pdf_report_enabled() -> bool:
    """Return True only when ENABLE_PDF_REPORT is explicitly enabled."""
    return os.getenv("ENABLE_PDF_REPORT", "").strip().lower() in {"1", "true", "yes", "on"}


def _find_logo_data_uri() -> str:
    for p in LOGO_CANDIDATES:
        if p.exists():
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            return f"data:image/png;base64,{b64}"
    return ""


def _find_chrome_executable() -> Optional[str]:
    for candidate in CHROME_CANDIDATES:
        if candidate and Path(candidate).exists():
            return candidate
    return None


def _clean_text(val: Any, max_len: int = 220) -> str:
    """Strip markdown markers and normalize whitespace for clean PDF rendering."""
    if val is None:
        return ""
    text = str(val)
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_len:
        text = text[: max_len - 3].rstrip(" ,;.") + "..."
    return text


def _extract_template_section(report_text: str, heading: str) -> str:
    """Extract a concise value from `Report template.txt` formatted text."""
    if not report_text:
        return ""
    pattern = re.compile(
        rf"^(?:\*\*|###\s*)?{re.escape(heading)}\s*[-:]?(?:\*\*)?\s*(.*)$",
        flags=re.IGNORECASE | re.MULTILINE,
    )
    match = pattern.search(report_text)
    if not match:
        return ""
    inline = match.group(1).strip()
    if inline:
        return _clean_text(inline)

    start = match.end()
    tail = report_text[start:].splitlines()
    collected: list[str] = []
    stop_prefixes = (
        "general evaluation:",
        "fetal heart rate:",
        "heart -",
        "cardiac situs:",
        "organ situs:",
        "4 chamber view:",
        "lvot:",
        "rvot:",
        "3vv:",
        "3vtv:",
        "impression -",
    )
    for line in tail:
        s = line.strip()
        if not s:
            if collected:
                break
            continue
        low = re.sub(r"^[*#\s]+", "", s).lower()
        if any(low.startswith(p) for p in stop_prefixes):
            break
        collected.append(s.lstrip("-• ").strip())
        if len(" ".join(collected)) >= 200:
            break
    return _clean_text(" ".join(collected))


def _by_code_map(assessments: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in assessments or []:
        if isinstance(row, dict):
            code = str(row.get("question_code", "")).strip().upper()
            if code:
                out[code] = row
    return out


def _summarize_codes(
    by_code: dict[str, dict[str, Any]],
    codes: list[str],
    normal_label: str = "Normal",
) -> str:
    """
    Summarize a Model 2 question group (`assessments` rows).
    Returns `NA` with no extra comments when no questions in the group are answered.
    """
    rows = [by_code[c] for c in codes if c in by_code]
    if not rows:
        return "NA"

    red_flags = [r for r in rows if r.get("status") == "RED_FLAG"]
    if red_flags:
        parts = []
        for r in red_flags[:2]:
            obs = _clean_text(r.get("observation"), max_len=95)
            rule = r.get("rule_id")
            parts.append(f"{obs} ({rule})" if rule else obs)
        return _clean_text("Abnormal: " + "; ".join(p for p in parts if p), max_len=210) or "NA"

    no_flags = [r for r in rows if r.get("status") == "NO_FLAG"]
    if no_flags:
        return normal_label

    return "NA"


def extract_cardiac_report_fields(payload: dict[str, Any]) -> dict[str, str]:
    """
    Map Model 2's 68-question `assessments` output (or direct mock JSON) into
    the exact 7 CARDIAC FINDINGS fields + IMPRESSION required by the PDF layout.
    Unanswered / unassessed question groups return `NA` with no extra comments.
    """
    assessments = payload.get("assessments") or []
    by_code = _by_code_map(assessments)
    report_text = payload.get("direct_report") or payload.get("answer") or ""
    triage_status = str(payload.get("triage_status", "")).strip().upper()
    red_flags = payload.get("red_flags") or []

    # 1. Fetal heart rate -> Model 2 question C06
    fhr = _clean_text(payload.get("fetal_heart_rate"))
    if not fhr:
        c06 = by_code.get("C06", {})
        if c06.get("status") in {"NO_FLAG", "RED_FLAG"} and c06.get("observation"):
            obs = _clean_text(c06.get("observation"), max_len=120)
            m = re.search(r"(\d{2,3}(?:\s*[-–]\s*\d{2,3})?)\s*(?:bpm|beats/min|beats per min)", obs, re.I)
            fhr = f"{m.group(1)} beats/min" if m else obs
        else:
            fhr = "NA"

    # 2. Cardiac situs -> Model 2 questions S01-S04, C01-C03
    situs = _clean_text(payload.get("cardiac_situs"))
    if not situs:
        situs_codes = ["S01", "S02", "S03", "S04", "C01", "C02", "C03"]
        situs = _summarize_codes(by_code, situs_codes, normal_label="Normal (situs solitus)")

    # 3. Four-chamber view -> Model 2 questions C01-C28 (excluding C06 FHR)
    four_cv = _clean_text(payload.get("four_chamber_view"))
    if not four_cv:
        four_cv_codes = [f"C{i:02d}" for i in range(1, 29) if i != 6]
        four_cv = _summarize_codes(by_code, four_cv_codes, normal_label="Normal")

    # 4. Atrial and ventricular size -> Model 2 questions C04, C09, C23, C24, C25
    chamber_size = _clean_text(payload.get("atrial_ventricular_size"))
    if not chamber_size:
        size_codes = ["C04", "C09", "C23", "C24", "C25"]
        chamber_size = _summarize_codes(
            by_code,
            size_codes,
            normal_label="Both atria and ventricles appear normal in size.",
        )

    # 5. Ventriculoarterial connection -> Model 2 questions L01, L02, R01, R02, R04
    va_conn = _clean_text(payload.get("ventriculoarterial_connection"))
    if not va_conn:
        va_codes = ["L01", "L02", "R01", "R02", "R04"]
        va_conn = _summarize_codes(by_code, va_codes, normal_label="Appears normal")

    # 6. Three-vessel view -> Model 2 questions V01-V05
    three_vv = _clean_text(payload.get("three_vessel_view"))
    if not three_vv:
        vv_codes = ["V01", "V02", "V03", "V04", "V05"]
        three_vv = _summarize_codes(by_code, vv_codes, normal_label="Normal")

    # 7. Left and right ventricular outflow tracts (LVOT / RVOT) -> L01-L06, R01-R08
    outflow = _clean_text(payload.get("outflow_tracts") or payload.get("lvot_rvot"))
    if not outflow:
        lvot_codes = [f"L{i:02d}" for i in range(1, 7)]
        rvot_codes = [f"R{i:02d}" for i in range(1, 9)]
        lvot_summary = _summarize_codes(by_code, lvot_codes, normal_label="Normal")
        rvot_summary = _summarize_codes(by_code, rvot_codes, normal_label="Normal")
        if lvot_summary == "NA" and rvot_summary == "NA":
            outflow = "NA"
        elif lvot_summary == rvot_summary:
            outflow = lvot_summary
        else:
            outflow = _clean_text(f"LVOT: {lvot_summary} | RVOT: {rvot_summary}", max_len=210)

    # 8. Impression
    impression = _clean_text(payload.get("impression"), max_len=460)
    if not impression:
        if red_flags:
            flag_notes = []
            for rf in red_flags[:3]:
                code = rf.get("question_code", "")
                rule = rf.get("rule_id", "")
                obs = _clean_text(rf.get("observation"), max_len=120)
                prefix = f"[{code}/{rule}]" if code and rule else (code or rule)
                flag_notes.append(f"{prefix} {obs}".strip())
            impression = _clean_text(
                "Flagged cardiac finding(s): " + "; ".join(flag_notes) + ".",
                max_len=460,
            )
        elif triage_status == "NO_FLAG":
            impression = "No obvious structural defect is seen in the fetal heart on the present scan."
        else:
            imp_from_txt = _extract_template_section(report_text, "Impression")
            impression = _clean_text(imp_from_txt, max_len=460) if imp_from_txt else "NA"

    return {
        "fetal_heart_rate": fhr or "NA",
        "cardiac_situs": situs or "NA",
        "four_chamber_view": four_cv or "NA",
        "atrial_ventricular_size": chamber_size or "NA",
        "ventriculoarterial_connection": va_conn or "NA",
        "three_vessel_view": three_vv or "NA",
        "outflow_tracts": outflow or "NA",
        "impression": impression or "NA",
    }


def render_fetal_heart_html(payload: dict[str, Any]) -> str:
    """Build standalone HTML + CSS matching `Wombcare_Fetal_Heart_USG_Report_Format.pdf`."""
    fields = extract_cardiac_report_fields(payload)
    logo_uri = _find_logo_data_uri()
    logo_html = (
        f'<img class="brand-logo" src="{logo_uri}" alt="WombCare" />'
        if logo_uri
        else '<div class="brand-fallback">WombCare</div>'
    )

    rows = [
        ("Fetal heart rate", fields["fetal_heart_rate"]),
        ("Cardiac situs", fields["cardiac_situs"]),
        ("Four-chamber view", fields["four_chamber_view"]),
        ("Atrial and ventricular size", fields["atrial_ventricular_size"]),
        ("Ventriculoarterial connection", fields["ventriculoarterial_connection"]),
        ("Three-vessel view", fields["three_vessel_view"]),
        ("Left and right ventricular outflow tracts<br>(LVOT / RVOT)", fields["outflow_tracts"]),
    ]
    rows_html = "\n".join(
        f"""
        <tr>
          <td class="col-label">{label}</td>
          <td class="col-value">{html.escape(val)}</td>
        </tr>
        """
        for label, val in rows
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>WombCare - Fetal Heart Ultrasound Report</title>
<style>
  @page {{
    size: A4;
    margin: 0;
  }}

  * {{
    box-sizing: border-box;
    -webkit-print-color-adjust: exact !important;
    print-color-adjust: exact !important;
  }}

  html, body {{
    margin: 0;
    padding: 0;
    width: 595.28pt;
    height: 841.89pt;
    background: #FFFFFF;
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    color: #24212A;
    overflow: hidden;
  }}

  .page {{
    position: relative;
    width: 595.28pt;
    height: 841.89pt;
    background: #FFFFFF;
    padding-top: 30pt;
  }}

  /* Header card: rect=[34, 30, 561.3, 120] fill=#FFFBF9 */
  .header-banner {{
    margin: 0 34pt;
    height: 90pt;
    background-color: #FFFBF9;
    padding: 9pt 12pt 9pt 7pt;
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
  }}

  .header-left {{
    display: flex;
    flex-direction: column;
    align-items: flex-start;
  }}

  .brand-logo {{
    width: 179pt;
    height: 58.7pt;
    object-fit: contain;
    display: block;
  }}

  .brand-fallback {{
    font-size: 18pt;
    font-weight: 700;
    color: #78249A;
    padding: 16pt 0 10pt 11pt;
  }}

  .brand-tagline {{
    margin-left: 11pt;
    margin-top: 1.5pt;
    font-size: 8.5pt;
    line-height: 1.25;
    color: #65606B;
    font-weight: 400;
  }}

  .header-right {{
    text-align: right;
    padding-top: 10.5pt;
  }}

  .report-title {{
    font-size: 11.8pt;
    font-weight: 700;
    line-height: 1.48;
    color: #78249A;
    letter-spacing: 0.1pt;
    text-transform: uppercase;
  }}

  .report-subtitle {{
    margin-top: 6pt;
    font-size: 9.1pt;
    line-height: 1.3;
    color: #65606B;
    font-weight: 400;
  }}

  /* Purple divider rule: rect=[44, 130, 551.3, 130] stroke=#77239A 1pt */
  .header-rule {{
    margin: 10pt 44pt 0 44pt;
    height: 1pt;
    background-color: #77239A;
    border: none;
  }}

  .content {{
    margin: 26pt 44pt 0 44pt;
  }}

  .section-heading {{
    font-size: 11.5pt;
    font-weight: 700;
    color: #78249A;
    letter-spacing: 0.15pt;
    text-transform: uppercase;
    margin: 0 0 13pt 0;
  }}

  .findings-table {{
    width: 100%;
    border-collapse: collapse;
    table-layout: fixed;
  }}

  .findings-table tr td {{
    border-bottom: 0.5pt solid #DFDAE4;
    vertical-align: top;
    line-height: 1.32;
  }}

  .col-label {{
    width: 49%;
    padding: 14pt 12pt 14pt 1pt;
    font-size: 10.6pt;
    color: #24212A;
    font-weight: 400;
  }}

  .col-value {{
    width: 51%;
    padding: 14pt 0 14pt 0;
    font-size: 11.0pt;
    color: #24212A;
    font-weight: 400;
    word-wrap: break-word;
  }}

  .impression-section {{
    margin-top: 29pt;
  }}

  .impression-section .section-heading {{
    margin-bottom: 9pt;
  }}

  /* Impression box: rect=[44, 585, 551.3, 652] fill=#F6F2F9 left-bar=#77239A 2.4pt */
  .impression-box {{
    background-color: #F6F2F9;
    border-left: 2.4pt solid #77239A;
    padding: 20pt 16pt 20pt 14pt;
    min-height: 67pt;
    display: flex;
    align-items: center;
  }}

  .impression-text {{
    font-size: 11.3pt;
    line-height: 1.42;
    color: #24212A;
    margin: 0;
  }}

  /* Footer: line at y=787, text at y=796.4 */
  .footer {{
    position: absolute;
    left: 44pt;
    right: 44pt;
    bottom: 33pt;
    border-top: 0.5pt solid #DFDAE4;
    padding-top: 8.5pt;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}

  .footer-brand {{
    font-size: 8.6pt;
    font-weight: 700;
    color: #78249A;
  }}

  .footer-note {{
    font-size: 8.3pt;
    color: #65606B;
    font-weight: 400;
  }}
</style>
</head>
<body>
  <div class="page">
    <header class="header-banner">
      <div class="header-left">
        {logo_html}
        <div class="brand-tagline">AI-based fetal ultrasound analysis</div>
      </div>
      <div class="header-right">
        <div class="report-title">FETAL HEART<br>ULTRASOUND REPORT</div>
        <div class="report-subtitle">Fetal cardiac screening</div>
      </div>
    </header>

    <hr class="header-rule" />

    <main class="content">
      <h2 class="section-heading">CARDIAC FINDINGS</h2>
      <table class="findings-table">
        <tbody>
          {rows_html}
        </tbody>
      </table>

      <section class="impression-section">
        <h2 class="section-heading">IMPRESSION</h2>
        <div class="impression-box">
          <p class="impression-text">{html.escape(fields["impression"])}</p>
        </div>
      </section>
    </main>

    <footer class="footer">
      <span class="footer-brand">WombCare</span>
      <span class="footer-note">Fetal heart ultrasound</span>
    </footer>
  </div>
</body>
</html>
"""


def generate_fetal_heart_pdf(payload: dict[str, Any]) -> bytes:
    """
    Render the Fetal Heart Ultrasound Report HTML + CSS to a single-page A4 PDF
    via headless Chromium/Playwright with `print_background=True`.
    """
    html_doc = render_fetal_heart_html(payload)
    chrome_exe = _find_chrome_executable()

    launch_kwargs: dict[str, Any] = {
        "headless": True,
        "args": ["--no-sandbox", "--disable-gpu"],
    }
    if chrome_exe:
        launch_kwargs["executable_path"] = chrome_exe

    with sync_playwright() as p:
        browser = p.chromium.launch(**launch_kwargs)
        try:
            page = browser.new_page(viewport={"width": 794, "height": 1123})
            page.set_content(html_doc, wait_until="load")
            pdf_bytes = page.pdf(
                format="A4",
                print_background=True,
                margin={"top": "0mm", "right": "0mm", "bottom": "0mm", "left": "0mm"},
                prefer_css_page_size=True,
            )
        finally:
            browser.close()

    return pdf_bytes
