"""
Aman Clinical Fetal Cardiac Screening Configuration & Alert Rules
=================================================================
Loads and structures the clinical artifacts in `aman/`:
  - `aman/Reference keys.json`       (68 REF-* criteria + linked rag-only evidence IDs)
  - `aman/68 questions.txt`          (screening rules & comparison guidance)
  - `aman/Report template.txt`       (prescribed Agent 2 clinical report template)
  - `aman/All three system prompts.txt` (Request 1, Request 2, Request 3 instructions)

Also defines an explicit, ISUOG-aligned `ALERT_RULES` table (RULE-*) so Agent 1
(Request 2) can issue grounded `RED_FLAG` alerts with verifiable rule identifiers,
and resolves exact `evidence_id` records from `rag-only/records/evidence.jsonl`.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from pipeline2_rag import RAG_DIR, load_sources_and_evidence

BASE_DIR = Path(__file__).parent.resolve()
AMAN_DIR = BASE_DIR / "aman"

REFERENCE_KEYS_PATH = AMAN_DIR / "Reference keys.json"
REPORT_TEMPLATE_PATH = AMAN_DIR / "Report template.txt"
QUESTIONS_TEXT_PATH = AMAN_DIR / "68 questions.txt"

# View codes supplied to Request 1 (Agent 1 - Identify views)
VIEW_CODES: tuple[str, ...] = (
    "SITUS",
    "4CV",
    "LVOT",
    "RVOT",
    "3VV",
    "3VTV",
    "UNKNOWN",
    "TRANSITION",
)

# Normalize between Request 1/3 ("3VTV") and Reference keys.json ("3VT")
VIEW_TO_REF_VIEW: dict[str, str] = {
    "SITUS": "SITUS",
    "4CV": "4CV",
    "LVOT": "LVOT",
    "RVOT": "RVOT",
    "3VV": "3VV",
    "3VTV": "3VT",
    "3VT": "3VT",
}

REF_VIEW_TO_DISPLAY: dict[str, str] = {
    "SITUS": "SITUS",
    "4CV": "4CV",
    "LVOT": "LVOT",
    "RVOT": "RVOT",
    "3VV": "3VV",
    "3VT": "3VTV",
}

CARDIAC_CANONICAL_VIEWS: tuple[str, ...] = ("SITUS", "4CV", "LVOT", "RVOT", "3VV", "3VT")

# Supporting landmarks where nonvisualization alone must NEVER trigger RED_FLAG
SUPPORTING_ONLY_CODES: frozenset[str] = frozenset({"C26", "C27", "T09", "T10"})

# Approved ISUOG-aligned study alert rules (RULE-*) for Request 2 RED_FLAG gating.
# Each rule requires a demonstrated abnormal finding on adequate visualization —
# never nonvisualization or poor image quality alone.
ALERT_RULES: dict[str, dict[str, str]] = {
    "S02": {
        "rule_id": "RULE-S02",
        "condition": "Stomach bubble demonstrated on the fetal right or midline after fetal laterality is verified (heterotaxy / situs inversus / situs ambiguous).",
    },
    "S03": {
        "rule_id": "RULE-S03",
        "condition": "Descending aorta positioned anomalously (e.g., right of spine or anterior midline juxtaposition with IVC) with verified laterality.",
    },
    "S04": {
        "rule_id": "RULE-S04",
        "condition": "Inferior vena cava absent in expected right-paraspinal position with azygos/hemiazygos continuation or discordant position relative to aorta with verified laterality.",
    },
    "C01": {
        "rule_id": "RULE-C01",
        "condition": "Heart predominantly located in the fetal right hemithorax or midline (dextroposition / mesocardia / dextrocardia) with verified laterality.",
    },
    "C02": {
        "rule_id": "RULE-C02",
        "condition": "Cardiac apex oriented toward the fetal right or midline (abnormal cardiac axis / malposition) with verified laterality.",
    },
    "C03": {
        "rule_id": "RULE-C03",
        "condition": "Measured cardiac axis outside the normal 45° ± 20° (i.e., < 25° or > 65° leftward, or rightward) in an oriented transverse plane with spine and sternum visible.",
    },
    "C04": {
        "rule_id": "RULE-C04",
        "condition": "Demonstrated cardiomegaly with cardiothoracic area ratio clearly exceeding one-third (> 0.33) in the same transverse thoracic plane.",
    },
    "C05": {
        "rule_id": "RULE-C05",
        "condition": "Persistent or recurrent irregular cardiac rhythm (ectopy, heart block, or sustained arrhythmia) demonstrated on cine or time-resolved recording.",
    },
    "C06": {
        "rule_id": "RULE-C06",
        "condition": "Fetal heart rate outside 120–160 bpm (sustained bradycardia < 110–120 bpm or tachycardia > 160–180 bpm) verified via reliable timing or device output.",
    },
    "C07": {
        "rule_id": "RULE-C07",
        "condition": "Demonstrated pericardial effusion (> 2 mm fluid layer at end-systole with spatial calibration, or circumferential pericardial fluid separating epicardium and pericardium).",
    },
    "C08": {
        "rule_id": "RULE-C08",
        "condition": "Single/common atrium or abnormal atrial number demonstrated in an adequately visualized four-chamber view.",
    },
    "C09": {
        "rule_id": "RULE-C09",
        "condition": "Marked atrial size disproportion demonstrated between right and left atria in an adequately visualized four-chamber view.",
    },
    "C10": {
        "rule_id": "RULE-C10",
        "condition": "Restrictive, closed, or aneurysmal/intact atrial septum with absent foramen ovale patency demonstrated on dynamic recording.",
    },
    "C11": {
        "rule_id": "RULE-C11",
        "condition": "Foramen ovale flap bowing or herniating abnormally into the right atrium rather than the left atrium (verified laterality).",
    },
    "C12": {
        "rule_id": "RULE-C12",
        "condition": "Absent or severely restricted excursion of the foramen ovale flap on dynamic cine assessment.",
    },
    "C13": {
        "rule_id": "RULE-C13",
        "condition": "Demonstrable defect or absence of the septum primum adjacent to the cardiac crux (ostium primum ASD / AVSD).",
    },
    "C14": {
        "rule_id": "RULE-C14",
        "condition": "Demonstrated anomalous pulmonary venous drainage or dilated confluence posterior to the left atrium (only when positively seen; nonvisualization alone is not a red flag).",
    },
    "C15": {
        "rule_id": "RULE-C15",
        "condition": "Loss of integrity of the cardiac crux (deficient primum septum, inlet VSD, or linear insertion of AV valves).",
    },
    "C16": {
        "rule_id": "RULE-C16",
        "condition": "Single/common atrioventricular valve or atretic/imperforate AV valve demonstrated in an adequately visualized 4CV.",
    },
    "C17": {
        "rule_id": "RULE-C17",
        "condition": "Restricted, tethered, or absent tricuspid valve opening on cine assessment.",
    },
    "C18": {
        "rule_id": "RULE-C18",
        "condition": "Incomplete closure, prolapse, or Ebstein-like apical displacement of the tricuspid valve.",
    },
    "C19": {
        "rule_id": "RULE-C19",
        "condition": "Restricted, dysplastic, or absent mitral valve opening on cine assessment.",
    },
    "C20": {
        "rule_id": "RULE-C20",
        "condition": "Incomplete mitral valve closure or abnormal coaptation demonstrated on cine assessment.",
    },
    "C21": {
        "rule_id": "RULE-C21",
        "condition": "Loss of normal differential AV valve insertion (linear insertion at the same level, or mitral valve inserted more apically than tricuspid).",
    },
    "C22": {
        "rule_id": "RULE-C22",
        "condition": "Single ventricle or functionally univentricular heart demonstrated in an adequately visualized 4CV.",
    },
    "C23": {
        "rule_id": "RULE-C23",
        "condition": "Marked ventricular size disproportion or ventricular hypoplasia at midgestation (e.g., HLHS or HRHS pattern).",
    },
    "C24": {
        "rule_id": "RULE-C24",
        "condition": "Demonstrated ventricular myocardial wall thickening / hypertrophy or endocardial fibroelastosis.",
    },
    "C25": {
        "rule_id": "RULE-C25",
        "condition": "Marked asymmetric ventricular wall thickness between right and left ventricles.",
    },
    "C28": {
        "rule_id": "RULE-C28",
        "condition": "Demonstrable discontinuity of the interventricular septum (VSD) confirmed away from pure apical-parallel acoustic dropout.",
    },
    "L01": {
        "rule_id": "RULE-L01",
        "condition": "Ventriculoarterial discordance or double-outlet origin from LVOT (artery arising from morphological LV is not the aorta, or single overriding vessel).",
    },
    "L02": {
        "rule_id": "RULE-L02",
        "condition": "Loss of septoaortic continuity (overriding aorta / malalignment VSD / subaortic conus) demonstrated in LVOT.",
    },
    "L03": {
        "rule_id": "RULE-L03",
        "condition": "Vessel arising from the morphological left ventricle bifurcates proximally (indicating pulmonary artery arising from LV — TGA).",
    },
    "L04": {
        "rule_id": "RULE-L04",
        "condition": "Aortic valve leaflet thickening, dysplasia, or echogenic narrowing demonstrated in LVOT.",
    },
    "L05": {
        "rule_id": "RULE-L05",
        "condition": "Restricted, doming, or absent aortic valve opening on cine assessment.",
    },
    "L06": {
        "rule_id": "RULE-L06",
        "condition": "Abnormal or incomplete aortic valve closure on cine assessment.",
    },
    "R01": {
        "rule_id": "RULE-R01",
        "condition": "Ventriculoarterial discordance or abnormal RV outflow origin (artery arising from morphological RV is not the main pulmonary artery, or single arterial trunk).",
    },
    "R02": {
        "rule_id": "RULE-R02",
        "condition": "RV outflow artery fails to course anterior to the ascending aorta or runs parallel to it.",
    },
    "R03": {
        "rule_id": "RULE-R03",
        "condition": "Vessel arising from the morphological RV fails to bifurcate into branch pulmonary arteries despite adequate visualization.",
    },
    "R04": {
        "rule_id": "RULE-R04",
        "condition": "Parallel great arteries without normal proximal crossover demonstrated on linked outflow-tract views or sweep.",
    },
    "R05": {
        "rule_id": "RULE-R05",
        "condition": "Marked caliber disproportion between the main pulmonary artery and ascending aorta (e.g., pulmonary stenosis/atresia or dilated MPA).",
    },
    "R06": {
        "rule_id": "RULE-R06",
        "condition": "Pulmonary valve leaflet thickening or dysplasia demonstrated in RVOT.",
    },
    "R07": {
        "rule_id": "RULE-R07",
        "condition": "Restricted, doming, or absent pulmonary valve opening on cine assessment.",
    },
    "R08": {
        "rule_id": "RULE-R08",
        "condition": "Abnormal or incomplete pulmonary valve closure on cine assessment.",
    },
    "V01": {
        "rule_id": "RULE-V01",
        "condition": "Abnormal mediastinal vessel count in 3VV (2 vessels, 4 vessels such as persistent LSVC, or single vessel) with adequate visualization.",
    },
    "V02": {
        "rule_id": "RULE-V02",
        "condition": "Unidentified, supernumerary, or absent expected great vessel (PA, Ao, or RSVC) in an adequate 3VV.",
    },
    "V03": {
        "rule_id": "RULE-V03",
        "condition": "Abnormal left-to-right vessel sequence (deviating from PA -> Ao -> SVC) in an oriented 3VV.",
    },
    "V04": {
        "rule_id": "RULE-V04",
        "condition": "Abnormal anteroposterior alignment of the three mediastinal vessels (e.g., anterior aorta).",
    },
    "V05": {
        "rule_id": "RULE-V05",
        "condition": "Marked caliber abnormality or reversed size progression across PA, Ao, and SVC in 3VV.",
    },
    "T01": {
        "rule_id": "RULE-T01",
        "condition": "Trachea compressed, displaced, or encircled by vascular ring structures.",
    },
    "T02": {
        "rule_id": "RULE-T02",
        "condition": "Interrupted, severely hypoplastic, or absent transverse aortic arch despite adequate 3VT plane.",
    },
    "T03": {
        "rule_id": "RULE-T03",
        "condition": "Discontinuity or atresia of the main pulmonary artery / ductal arch in 3VT.",
    },
    "T04": {
        "rule_id": "RULE-T04",
        "condition": "Right-sided aortic arch (aortic arch coursing to the fetal right of the trachea) or double aortic arch with verified laterality.",
    },
    "T05": {
        "rule_id": "RULE-T05",
        "condition": "Abnormal ductal arch sidedness relative to the trachea with verified laterality.",
    },
    "T06": {
        "rule_id": "RULE-T06",
        "condition": "Absent V-configuration convergence (e.g., U-sign vascular ring around trachea) in an adequate 3VT plane.",
    },
    "T07": {
        "rule_id": "RULE-T07",
        "condition": "Marked caliber disproportion between the transverse aortic arch and ductal arch (e.g., aortic coarctation/hypoplasia or ductal constriction).",
    },
    "T08": {
        "rule_id": "RULE-T08",
        "condition": "Abnormal inter-arch spatial relationship (aortic arch not lying immediately right of ductal arch) with verified laterality.",
    },
    "D01": {
        "rule_id": "RULE-D01",
        "condition": "Single diastolic AV inflow stream or absent inflow into one ventricle on suitable color Doppler.",
    },
    "D02": {
        "rule_id": "RULE-D02",
        "condition": "Demonstrated systolic tricuspid regurgitation on suitable color Doppler with verified cardiac phase and scale.",
    },
    "D03": {
        "rule_id": "RULE-D03",
        "condition": "Demonstrated systolic mitral regurgitation on suitable color Doppler with verified cardiac phase and scale.",
    },
    "D04": {
        "rule_id": "RULE-D04",
        "condition": "Reversed (retrograde) or aliased/turbulent obstructive systolic flow across the aortic valve on suitable color Doppler.",
    },
    "D05": {
        "rule_id": "RULE-D05",
        "condition": "Reversed (retrograde) or aliased/turbulent obstructive systolic flow across the pulmonary valve on suitable color Doppler.",
    },
    "D06": {
        "rule_id": "RULE-D06",
        "condition": "Retrograde flow in the transverse aortic arch on suitable color Doppler (suggestive of critical LVOT obstruction / HLHS).",
    },
    "D07": {
        "rule_id": "RULE-D07",
        "condition": "Retrograde flow in the ductal arch on suitable color Doppler (suggestive of critical RVOT obstruction / pulmonary atresia).",
    },
}


@lru_cache(maxsize=1)
def load_reference_data() -> dict[str, Any]:
    """Load and cache `aman/Reference keys.json`."""
    with open(REFERENCE_KEYS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def get_report_template() -> str:
    """Load and cache `aman/Report template.txt`."""
    return REPORT_TEMPLATE_PATH.read_text(encoding="utf-8").strip()


@lru_cache(maxsize=1)
def get_question_rules_text() -> str:
    """Extract the 'How to answer' and 'What to compare' guidance from `68 questions.txt`."""
    text = QUESTIONS_TEXT_PATH.read_text(encoding="utf-8")
    marker = "How to answer"
    idx = text.find(marker)
    return text[idx:].strip() if idx != -1 else ""


def normalize_view_code(view_code: str) -> str:
    """Normalize a view code (e.g. '3VTV' -> '3VT') to match Reference keys.json."""
    cleaned = (view_code or "").strip().upper()
    return VIEW_TO_REF_VIEW.get(cleaned, cleaned)


def resolve_evidence_records(
    ref_keys: list[str] | None = None,
    rag_dir: Path | str = RAG_DIR,
) -> tuple[dict[str, list[dict[str, str]]], list[dict[str, Any]]]:
    """
    Resolve exact `evidence_id` entries from `aman/Reference keys.json` against
    `rag-only/records/evidence.jsonl` and `sources.jsonl`.

    Returns:
      - by_ref: { "REF-C01": [{"evidence_id": ..., "text": ..., "citation": ...}, ...], ... }
      - unique_citations: deduplicated citation dicts for UI / API rendering
    """
    ref_data = load_reference_data()
    references = ref_data.get("references", {})
    sources, evidence = load_sources_and_evidence(rag_dir)

    target_keys = ref_keys if ref_keys is not None else list(references.keys())
    by_ref: dict[str, list[dict[str, str]]] = {}
    seen_eids: set[str] = set()
    unique_citations: list[dict[str, Any]] = []

    for rk in target_keys:
        entry = references.get(rk)
        if not entry:
            continue
        resolved_list: list[dict[str, str]] = []
        for rec_ptr in entry.get("records", []):
            eid = rec_ptr.get("evidence_id", "")
            field = rec_ptr.get("field", "paraphrase_en")
            ev = evidence.get(eid)
            if not ev:
                continue
            text = (ev.get(field) or ev.get("paraphrase_en") or ev.get("original_excerpt") or "").strip()
            paper_id = ev.get("paper_id", "")
            src = sources.get(paper_id, {})
            title = src.get("title") or entry.get("guideline", "") or "ISUOG 2023 Fetal Cardiac Screening"
            loc = ev.get("source_location") or {}
            page = loc.get("page") or ", ".join(str(p) for p in entry.get("guideline_pdf_pages", []))
            section = loc.get("section") or entry.get("locator", "")
            cit_str = f"Carvalho et al. 2023 (ISUOG) · p.{page} ({section})" if page else title

            resolved_list.append({
                "evidence_id": eid,
                "text": text,
                "citation": cit_str,
            })

            if eid not in seen_eids:
                seen_eids.add(eid)
                unique_citations.append({
                    "evidence_id": eid,
                    "ref_key": rk,
                    "question_code": entry.get("question_code", ""),
                    "label": f"{rk} · {eid} ({cit_str})",
                    "text": text,
                })
        by_ref[rk] = resolved_list

    return by_ref, unique_citations


def build_questions_payload(
    target_views: list[str],
    include_doppler: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """
    Build a Request-2 structured questions & guidance payload (matching `Request 2 - 4CV example.json`)
    for the requested view codes, enriched with approved `ALERT_RULES` and resolved `rag-only` evidence.

    Returns:
      - questions: list of {"code", "view", "question", "source_key", "is_doppler", "supporting_only"}
      - guidance:  dict keyed by REF-* containing criterion, when_to_answer, alert_rule, evidence
      - citations: deduplicated resolved evidence citation dicts
    """
    ref_data = load_reference_data()
    references = ref_data.get("references", {})
    normalized_views = {normalize_view_code(v) for v in target_views if v}

    selected_ref_keys: list[str] = []
    questions: list[dict[str, Any]] = []

    for rk, entry in references.items():
        q_code = entry.get("question_code", "")
        q_view = entry.get("view", "")
        is_doppler = q_code.startswith("D")
        if q_view not in normalized_views:
            continue
        if is_doppler and not include_doppler:
            continue
        selected_ref_keys.append(rk)
        questions.append({
            "code": q_code,
            "view": REF_VIEW_TO_DISPLAY.get(q_view, q_view),
            "question": entry.get("question", ""),
            "source_key": rk,
            "is_doppler": is_doppler,
            "supporting_only": q_code in SUPPORTING_ONLY_CODES,
        })

    by_ref, citations = resolve_evidence_records(selected_ref_keys)
    guidance: dict[str, dict[str, Any]] = {}

    for rk in selected_ref_keys:
        entry = references[rk]
        q_code = entry.get("question_code", "")
        rule = ALERT_RULES.get(q_code)
        ev_texts = [item["text"] for item in by_ref.get(rk, []) if item.get("text")]

        g_entry: dict[str, Any] = {
            "criterion": entry.get("reference", ""),
            "when_to_answer": entry.get("prerequisite", ""),
            "locator": entry.get("locator", ""),
            "rag_evidence": ev_texts,
        }
        if rule:
            g_entry["alert_rule"] = rule
        elif q_code in SUPPORTING_ONLY_CODES:
            g_entry["alert_rule_note"] = (
                "Supporting anatomical landmark only. Nonvisualization alone does not establish pathology or RED_FLAG."
            )
        guidance[rk] = g_entry

    return questions, guidance, citations


def build_compact_questions_payload(
    target_views: list[str] | None = None,
) -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, str],
    list[dict[str, Any]],
]:
    """
    Build a compact Request-2 questions & guidance payload for the specified
    views (or all 68 questions if `target_views` is None), deduplicating shared
    `rag-only` evidence texts into `evidence_by_id`.
    """
    ref_data = load_reference_data()
    references = ref_data.get("references", {})
    allowed_views = (
        {normalize_view_code(v) for v in target_views if v}
        if target_views is not None
        else None
    )

    selected_ref_keys = [
        rk for rk, entry in references.items()
        if allowed_views is None or entry.get("view", "") in allowed_views
    ]
    by_ref, citations = resolve_evidence_records(selected_ref_keys)

    questions: list[dict[str, Any]] = []
    guidance: dict[str, dict[str, Any]] = {}
    evidence_by_id: dict[str, str] = {}

    for rk in selected_ref_keys:
        entry = references[rk]
        q_code = entry.get("question_code", "")
        q_view = entry.get("view", "")
        disp_view = REF_VIEW_TO_DISPLAY.get(q_view, q_view)
        is_doppler = q_code.startswith("D")

        questions.append({
            "code": q_code,
            "view": disp_view,
            "question": entry.get("question", ""),
            "source_key": rk,
            "is_doppler": is_doppler,
            "supporting_only": q_code in SUPPORTING_ONLY_CODES,
        })

        ev_ids: list[str] = []
        for item in by_ref.get(rk, []):
            eid = item.get("evidence_id", "")
            txt = item.get("text", "")
            if eid and txt:
                ev_ids.append(eid)
                evidence_by_id[eid] = txt

        g_entry: dict[str, Any] = {
            "criterion": entry.get("reference", ""),
            "when_to_answer": entry.get("prerequisite", ""),
            "locator": entry.get("locator", ""),
            "evidence_ids": ev_ids,
        }
        rule = ALERT_RULES.get(q_code)
        if rule:
            g_entry["alert_rule"] = rule
        elif q_code in SUPPORTING_ONLY_CODES:
            g_entry["alert_rule_note"] = (
                "Supporting anatomical landmark only. Nonvisualization alone does not establish pathology or RED_FLAG."
            )
        guidance[rk] = g_entry

    return questions, guidance, evidence_by_id, citations


def build_all_68_questions_payload() -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, str],
    list[dict[str, Any]],
]:
    """Return the complete 68-question Request-2 payload."""
    return build_compact_questions_payload(None)


def ensure_all_68_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Guarantee every one of the 68 canonical question codes appears in the final
    assessment list (preserving multiple rows if Agent 1 recorded conflicting ones),
    filling any omitted code as UNASSESSED in canonical order.
    """
    ref_data = load_reference_data()
    references = ref_data.get("references", {})

    by_code: dict[str, list[dict[str, Any]]] = {}
    extra_rows: list[dict[str, Any]] = []
    known_codes = {entry.get("question_code", "") for entry in references.values()}

    for r in rows:
        code = str(r.get("question_code", "")).strip().upper()
        if code in known_codes:
            by_code.setdefault(code, []).append(r)
        elif code:
            extra_rows.append(r)

    ordered: list[dict[str, Any]] = []
    for rk, entry in references.items():
        q_code = entry.get("question_code", "")
        q_view = entry.get("view", "")
        q_text = entry.get("question", "")
        disp_view = REF_VIEW_TO_DISPLAY.get(q_view, q_view)
        if q_code in by_code:
            for row in by_code[q_code]:
                enriched = dict(row)
                enriched.setdefault("question", q_text)
                if not enriched.get("question"):
                    enriched["question"] = q_text
                ordered.append(enriched)
        else:
            ordered.append({
                "question_code": q_code,
                "view": disp_view,
                "question": q_text,
                "observation": f"Not assessed in {disp_view}; required view or signal unavailable.",
                "media_refs": [],
                "limitation": f"No adequate {disp_view} visualization or signal in submitted media.",
                "reference_key": rk,
                "rule_id": None,
                "status": "UNASSESSED",
                "comparison_rationale": "Unavailable input; nonvisualization does not establish abnormality.",
            })

    ordered.extend(extra_rows)
    return ordered


def get_unassessed_rows_for_missing_views(
    assessed_views: set[str],
    doppler_present: bool,
) -> list[dict[str, Any]]:
    """
    Produce canonical UNASSESSED rows for every question whose view was not identified
    in Request 1 (or Doppler questions when no color Doppler is present).
    """
    ref_data = load_reference_data()
    references = ref_data.get("references", {})
    rows: list[dict[str, Any]] = []

    for rk, entry in references.items():
        q_code = entry.get("question_code", "")
        q_view = entry.get("view", "")
        disp_view = REF_VIEW_TO_DISPLAY.get(q_view, q_view)
        is_doppler = q_code.startswith("D")

        if q_view not in assessed_views:
            rows.append({
                "question_code": q_code,
                "view": disp_view,
                "question": entry.get("question", ""),
                "observation": f"{disp_view} plane was not identified in the submitted media.",
                "media_refs": [],
                "limitation": f"No {disp_view} image or cine segment available in this submission.",
                "reference_key": rk,
                "rule_id": None,
                "status": "UNASSESSED",
                "comparison_rationale": "Required imaging plane unavailable; nonvisualization does not establish abnormality.",
            })
        elif is_doppler and not doppler_present:
            rows.append({
                "question_code": q_code,
                "view": disp_view,
                "question": entry.get("question", ""),
                "observation": "Color Doppler imaging not present in the submitted media.",
                "media_refs": [],
                "limitation": "Color Doppler scale, orientation, and flow signals unavailable.",
                "reference_key": rk,
                "rule_id": None,
                "status": "UNASSESSED",
                "comparison_rationale": "Doppler questions require suitable color Doppler acquisition.",
            })

    return rows
