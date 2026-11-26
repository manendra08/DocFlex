"""
Run:  python -m pytest -q tests/
(No Ollama or internet needed — LLM calls are mocked and the RAG test uses
 deterministic fake embeddings.)
"""
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SAMPLES = ROOT / "sample_reports"

TMP = Path(tempfile.mkdtemp())
os.environ["DATABASE_PATH"] = str(TMP / "test.db")
os.environ["UPLOAD_DIR"] = str(TMP / "uploads")
os.environ["CHROMA_DIR"] = str(TMP / "chroma")


# ───────────────────────── ML core ─────────────────────────
def test_predict_full_and_shap():
    from core.predictor import DiseasePredictor
    p = DiseasePredictor.get()
    r = p.predict("diabetes", dict(pregnancies=5, glucose=155, blood_pressure=80, skin_thickness=35,
                                   insulin=140, bmi=38, diabetes_pedigree=0.65, age=50))
    assert 0 <= r["probability"] <= 1 and r["risk"] == int(r["probability"] >= 0.5)
    assert r["shap"]["contributions"][0]["label"] == "Plasma Glucose"


def test_liver_column_shift_is_fixed():
    """A clearly abnormal LFT must score much higher than a normal one."""
    from core.predictor import DiseasePredictor
    p = DiseasePredictor.get()
    sick = p.predict("liver", dict(age=55, gender="Male", tot_bil=3.2, direct_bil=1.6, alkphos=320, sgpt=110,
                                   sgot=150, tot_proteins=6.5, albumin=3.0, ag_ratio=0.85))
    well = p.predict("liver", dict(age=30, gender="Female", tot_bil=0.6, direct_bil=0.15, alkphos=90, sgpt=20,
                                   sgot=22, tot_proteins=7.2, albumin=4.4, ag_ratio=1.5))
    assert sick["probability"] > 0.9 > well["probability"] + 0.3


def test_kidney_rbc_coding():
    from core.predictor import DiseasePredictor
    p = DiseasePredictor.get()
    base = dict(bp=80, sg=1.015, al=1, su=0, bu=50, sc=1.4, sod=137, pot=4.6, hemo=12.5, wbcc=8400, rbcc=4.7, htn="0")
    normal = p.predict("kidney", {**base, "rbc": "1"}, explain=False)["probability"]
    abnormal = p.predict("kidney", {**base, "rbc": "0"}, explain=False)["probability"]
    assert abnormal > normal


def test_partial_inputs_marginalised():
    from core.predictor import DiseasePredictor
    r = DiseasePredictor.get().predict("heart", dict(age=55, sex="M", resting_bp=150), allow_missing=True)
    assert set(r["imputed"]) >= {"chest_pain", "max_hr"} and r["uncertainty"] > 0
    assert any(c["imputed"] for c in r["shap"]["contributions"])


def test_invalid_value_rejected():
    from core.predictor import DiseasePredictor
    with pytest.raises(ValueError):
        DiseasePredictor.get().predict("diabetes", dict(glucose=5000), allow_missing=True)


# ───────────────────────── extraction ─────────────────────────
def test_grade_parsing():
    from extraction.lab_catalog import grade_from_text, urine_rbc_status
    assert grade_from_text("++   Nil") == 2.0
    assert grade_from_text("Nil  Nil") == 0.0
    assert grade_from_text("Trace") == 0.5
    assert grade_from_text("3+") == 3.0
    assert urine_rbc_status("6-8 /hpf 0-2") == "0"
    assert urine_rbc_status("0-1 /hpf") == "1"


def _extract(name):
    from extraction.pipeline import process_report
    return process_report((SAMPLES / name).read_bytes(), name, use_llm=False)


def test_digital_report_extraction():
    r = _extract("lab_report_digital.pdf")
    m = {k: v["value"] for k, v in r["measurements"].items()}
    assert m["age"] == 56 and m["sex"] == "Male" and m["systolic_bp"] == 148
    assert m["glucose_pp"] == 232 and m["serum_creatinine"] == 2.6 and m["wbc_count"] == 9600
    assert m["alkaline_phosphatase"] == 168 and m["ag_ratio"] == 1.03
    assert m["urine_albumin"] == 2 and m["urine_sugar"] == 1 and m["urine_rbc"] == "0"
    assert m["total_cholesterol"] == 252 and m["hdl"] == 35
    assert r["readiness"]["kidney"]["status"] == "complete"
    assert r["model_inputs"]["diabetes"]["bmi"]["origin"] == "derived"


def test_si_unit_conversion():
    m = {k: v["value"] for k, v in _extract("lab_report_si_units.pdf")["measurements"].items()}
    assert abs(m["glucose_fasting"] - 90.1) < 0.5
    assert abs(m["serum_creatinine"] - 0.79) < 0.02
    assert m["wbc_count"] == 6800 and m["albumin"] == 4.5 and m["sex"] == "Female"


def test_cardiac_report():
    r = _extract("cardiology_tmt_report.pdf")
    hi = r["model_inputs"]["heart"]
    assert hi["resting_ecg"]["value"] == "ST" and hi["st_slope"]["value"] == "Flat"
    assert hi["exercise_angina"]["value"] == "Y" and hi["max_hr"]["value"] == 118 and hi["oldpeak"]["value"] == 2
    assert hi["fasting_bs"]["value"] == "1"


@pytest.mark.skipif(not (SAMPLES / "lab_report_scanned.pdf").exists(), reason="no scanned sample")
def test_scanned_report_ocr():
    r = _extract("lab_report_scanned.pdf")
    assert r["document"]["method"] == "ocr"
    m = {k: v["value"] for k, v in r["measurements"].items()}
    assert m.get("serum_creatinine") == 2.6 and m.get("glucose_pp") == 232


def test_llm_extractor_grounding(monkeypatch):
    from genai import llm, llm_extractor
    monkeypatch.setattr(llm, "available", lambda: True)
    fake = {k: None for k in llm_extractor._schema()["properties"]}
    fake.update(serum_creatinine=1.8, hemoglobin=99.0, sgpt_alt=230.0, sex="Male", chest_pain="ATA")
    monkeypatch.setattr(llm, "chat", lambda *a, **k: json.dumps(fake))
    out, _ = llm_extractor.extract_with_llm("Patient male. S. creat: 1.8 mg/dl. Haemoglobin low.")
    assert out["serum_creatinine"]["grounded"] is True
    assert "hemoglobin" not in out                 # 99 g/dL is implausible → rejected
    assert out["sgpt_alt"]["grounded"] is False    # not in text → flagged
    assert out["chest_pain"]["value"] == "ATA"


# ───────────────────────── RAG ─────────────────────────
@pytest.fixture(scope="session")
def retriever():
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from rag.retriever import MedicalRetriever
    r = MedicalRetriever(embeddings=DeterministicFakeEmbedding(size=384), reranker=None, persist_dir=TMP / "chroma")
    MedicalRetriever._instance = r
    return r


def test_retrieval(retriever):
    res = retriever.retrieve("What does high SGPT mean?", k=3)
    assert any("Liver" in r["title"] for r in res)
    assert all(r["references"] is not None for r in res)


# ───────────────────────── web app ─────────────────────────
@pytest.fixture(scope="session")
def client(retriever):
    from webapp import create_app
    app = create_app({"TESTING": True})
    c = app.test_client()
    r = c.post("/register", data={"name": "Test User", "email": "t@example.com", "password": "secret123"})
    assert r.status_code == 302
    return c


def _sse(resp):
    return [json.loads(l[6:]) for l in resp.get_data(as_text=True).splitlines() if l.startswith("data: ")]


def test_pages_render(client):
    for url in ["/dashboard", "/predict/heart", "/upload", "/chat", "/about"]:
        assert client.get(url).status_code == 200, url


def test_manual_predict_and_explain_offline(client, monkeypatch):
    from genai import llm
    monkeypatch.setattr(llm, "available", lambda: False)
    r = client.post("/api/predict/kidney", json={"values": {"sc": "3.5", "bu": "90", "hemo": "9", "htn": "1"}})
    data = r.get_json()
    assert r.status_code == 200 and data["id"] and data["imputed"]
    ev = _sse(client.post(f"/api/predictions/{data['id']}/explain"))
    assert ev[0]["type"] == "sources" and ev[-1]["type"] == "done"
    assert "## Summary" in "".join(e.get("text", "") for e in ev)


def test_report_flow(client, monkeypatch):
    from genai import llm
    monkeypatch.setattr(llm, "available", lambda: False)
    pdf = (SAMPLES / "lab_report_digital.pdf").read_bytes()
    r = client.post("/api/reports/upload", data={"file": (io.BytesIO(pdf), "lab.pdf"), "use_llm": "0"},
                    content_type="multipart/form-data")
    rep = r.get_json()
    assert r.status_code == 200 and rep["measurements"]
    inputs = {d: {k: v["value"] for k, v in rep["model_inputs"][d].items()} for d in ("kidney", "liver", "diabetes")}
    pr = client.post(f"/api/reports/{rep['id']}/predict", json={"inputs": inputs, "diseases": list(inputs)}).get_json()
    assert len(pr["predictions"]) == 3
    kid = next(p for p in pr["predictions"] if p["disease"] == "kidney")
    assert kid["risk"] == 1 and kid["doctors"]
    ev = _sse(client.post(f"/api/reports/{rep['id']}/explain"))
    assert ev[-1]["type"] == "done"
    assert client.get(f"/api/reports/{rep['id']}").get_json()["explanation"]

    # chat linked to the report, with a mocked streaming LLM
    monkeypatch.setattr(llm, "available", lambda: True)
    monkeypatch.setattr(llm, "resolve_model", lambda *a, **k: "medgemma:4b")
    captured = {}

    def fake_stream(system, messages, temperature=None):
        captured["prompt"] = messages[-1]["content"]
        yield "Your creatinine is high [1]. "
        yield "Please see a nephrologist."
    monkeypatch.setattr(llm, "stream", fake_stream)
    ev = _sse(client.post("/api/chat", json={"message": "Is my creatinine bad?", "report_id": rep["id"]}))
    assert ev[0]["type"] == "chat" and ev[-1]["type"] == "done"
    assert "Serum Creatinine: 2.6" in captured["prompt"] and "CONTEXT" in captured["prompt"]
    chat = client.get(f"/api/chats/{ev[0]['chat_id']}").get_json()
    assert [m["role"] for m in chat["messages"]] == ["user", "assistant"] and chat["messages"][1]["sources"]

    # emergency guardrail
    ev = _sse(client.post("/api/chat", json={"message": "I have chest pain right now", "chat_id": ev[0]["chat_id"]}))
    assert "112" in "".join(e.get("text", "") for e in ev if e["type"] == "token")


def test_auth_required():
    from webapp import create_app
    c = create_app({"TESTING": True}).test_client()
    assert c.get("/dashboard").status_code == 302
    assert c.post("/api/predict/diabetes", json={}).status_code == 401
