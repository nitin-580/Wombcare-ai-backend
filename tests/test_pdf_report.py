import io
import os
from pypdf import PdfReader
from fastapi.testclient import TestClient

import api
from pdf_report import extract_cardiac_report_fields, generate_fetal_heart_pdf


def _sample_normal_analyze_payload():
    """Realistic /analyze JSON payload matching api.py schema."""
    assessments = [
        {"question_code": "S01", "view": "SITUS", "observation": "Fetal left/right established from cephalic lie.", "status": "NO_FLAG", "limitation": "None"},
        {"question_code": "S02", "view": "SITUS", "observation": "Stomach bubble seen on the fetal left.", "status": "NO_FLAG", "limitation": "None"},
        {"question_code": "C01", "view": "4CV", "observation": "Greater proportion of heart in left hemithorax.", "status": "NO_FLAG", "limitation": "None"},
        {"question_code": "C02", "view": "4CV", "observation": "Cardiac apex oriented leftward.", "status": "NO_FLAG", "limitation": "None"},
        {"question_code": "C04", "view": "4CV", "observation": "Cardiothoracic ratio <= 1/3.", "status": "NO_FLAG", "limitation": "None"},
        {"question_code": "C05", "view": "4CV", "observation": "Regular cardiac rhythm throughout clip.", "status": "NO_FLAG", "limitation": "None"},
        {"question_code": "C06", "view": "4CV", "observation": "Measured fetal heart rate 128 bpm on M-mode.", "status": "NO_FLAG", "limitation": "None"},
        {"question_code": "C09", "view": "4CV", "observation": "Right and left atria appear equal in size.", "status": "NO_FLAG", "limitation": "None"},
        {"question_code": "C23", "view": "4CV", "observation": "Right and left ventricles comparable in size.", "status": "NO_FLAG", "limitation": "None"},
        {"question_code": "C28", "view": "4CV", "observation": "Interventricular septum appears continuous.", "status": "NO_FLAG", "limitation": "None"},
        {"question_code": "L01", "view": "LVOT", "observation": "Aorta arises from morphological LV.", "status": "NO_FLAG", "limitation": "None"},
        {"question_code": "L02", "view": "LVOT", "observation": "Septoaortic continuity preserved.", "status": "NO_FLAG", "limitation": "None"},
        {"question_code": "R01", "view": "RVOT", "observation": "Main pulmonary artery arises from morphological RV.", "status": "NO_FLAG", "limitation": "None"},
        {"question_code": "R04", "view": "RVOT", "observation": "Great arteries cross near origins.", "status": "NO_FLAG", "limitation": "None"},
        {"question_code": "V01", "view": "3VV", "observation": "Three mediastinal vessels visualized (PA, Ao, SVC).", "status": "NO_FLAG", "limitation": "None"},
    ]
    return {
        "session_id": "test-local-0001",
        "triage_status": "NO_FLAG",
        "has_cardiac_video": True,
        "red_flags": [],
        "assessments": assessments,
        "direct_report": "General evaluation:\n21w 3d routine screening.\nFetal heart rate: 128 beats/min",
        "answer": "No obvious structural defect is seen in the fetal heart on the present scan.",
    }


def test_feature_flag_gates_endpoints(monkeypatch):
    client = TestClient(api.app)

    monkeypatch.setenv("ENABLE_PDF_REPORT", "false")
    res_status = client.get("/pdf-report/status")
    assert res_status.status_code == 200
    assert res_status.json() == {"enabled": False}

    res_export = client.post("/export/pdf", json=_sample_normal_analyze_payload())
    assert res_export.status_code == 404

    monkeypatch.setenv("ENABLE_PDF_REPORT", "true")
    res_status_on = client.get("/pdf-report/status")
    assert res_status_on.status_code == 200
    assert res_status_on.json() == {"enabled": True}


def test_existing_health_and_reset_unchanged():
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok"}
    assert client.post("/reset").json()["status"] == "cleared"


def test_pdf_extraction_and_single_page_rendering(monkeypatch):
    monkeypatch.setenv("ENABLE_PDF_REPORT", "true")
    payload = _sample_normal_analyze_payload()
    fields = extract_cardiac_report_fields(payload)

    assert fields["fetal_heart_rate"] == "128 beats/min"
    assert fields["cardiac_situs"] == "Normal (situs solitus)"
    assert fields["four_chamber_view"] == "Normal"
    assert fields["atrial_ventricular_size"] == "Both atria and ventricles appear normal in size."
    assert fields["ventriculoarterial_connection"] == "Appears normal"
    assert fields["three_vessel_view"] == "Normal"
    assert fields["outflow_tracts"] == "Normal"
    assert fields["impression"] == "No obvious structural defect is seen in the fetal heart on the present scan."

    client = TestClient(api.app)
    resp = client.post("/export/pdf", json={"session_id": "test-local-0001", "analysis": payload})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert resp.content.startswith(b"%PDF-")

    reader = PdfReader(io.BytesIO(resp.content))
    assert len(reader.pages) == 1
    normalized_text = " ".join(reader.pages[0].extract_text().split())
    for expected in [
        "FETAL HEART",
        "ULTRASOUND REPORT",
        "CARDIAC FINDINGS",
        "Fetal heart rate",
        "128 beats/min",
        "Cardiac situs",
        "Normal (situs solitus)",
        "Four-chamber view",
        "Atrial and ventricular size",
        "Ventriculoarterial connection",
        "Three-vessel view",
        "LVOT / RVOT",
        "IMPRESSION",
        "WombCare",
        "Fetal heart ultrasound",
    ]:
        assert expected in normalized_text


def test_red_flag_mapping():
    payload = {
        "session_id": "test-flag-0002",
        "triage_status": "RED_FLAG",
        "has_cardiac_video": False,
        "red_flags": [
            {
                "question_code": "C28",
                "rule_id": "RULE-C28",
                "observation": "Perimembranous ventricular septal defect suspected.",
                "status": "RED_FLAG",
            }
        ],
        "assessments": [
            {"question_code": "S02", "status": "NO_FLAG", "observation": "Stomach on left."},
            {"question_code": "C01", "status": "NO_FLAG", "observation": "Heart in left hemithorax."},
            {"question_code": "C02", "status": "NO_FLAG", "observation": "Apex leftward."},
            {"question_code": "C28", "status": "RED_FLAG", "rule_id": "RULE-C28", "observation": "VSD suspected."},
        ],
    }
    pdf_bytes = generate_fetal_heart_pdf(payload)
    reader = PdfReader(io.BytesIO(pdf_bytes))
    assert len(reader.pages) == 1
    text = " ".join(reader.pages[0].extract_text().split())
    assert "RULE-C28" in text


def test_unanswered_model2_fields_return_na_without_comments():
    payload = {
        "session_id": "test-na-0003",
        "triage_status": "INDETERMINATE",
        "has_cardiac_video": False,
        "red_flags": [],
        "assessments": [
            {"question_code": "C06", "status": "UNASSESSED", "observation": "Not measurable on still."},
            {"question_code": "S01", "status": "INDETERMINATE", "observation": "Laterality unclear."},
            {"question_code": "C09", "status": "UNASSESSED", "observation": ""},
            {"question_code": "L01", "status": "UNASSESSED", "observation": ""},
            {"question_code": "R01", "status": "UNASSESSED", "observation": ""},
            {"question_code": "V01", "status": "UNASSESSED", "observation": ""},
        ],
    }
    fields = extract_cardiac_report_fields(payload)
    assert fields["fetal_heart_rate"] == "NA"
    assert fields["cardiac_situs"] == "NA"
    assert fields["four_chamber_view"] == "NA"
    assert fields["atrial_ventricular_size"] == "NA"
    assert fields["ventriculoarterial_connection"] == "NA"
    assert fields["three_vessel_view"] == "NA"
    assert fields["outflow_tracts"] == "NA"
    assert fields["impression"] == "NA"
