# 🏥 DocFlex v2 — Disease Risk Prediction & Medical Report Explanation with GenAI

DocFlex predicts the risk of **diabetes, heart disease, chronic kidney disease and liver disease**, and now (7th-semester upgrade) can **read your medical report** (digital or scanned PDF, or a photo), **extract the lab values automatically**, **explain every prediction with SHAP**, and **explain the report in plain language** through a **local AI health assistant** built on Ollama + Retrieval-Augmented Generation.

Everything — OCR, ML models, embeddings, vector DB and LLM — runs **locally**. No patient data leaves the machine.

---

## ✨ What's new in v2

| # | Feature | How it's built |
|---|---|---|
| 1 | **Medical report upload & extraction** | PyMuPDF text layer → if a page is scanned: OpenCV clean-up (denoise, projection-profile deskew, adaptive threshold) + Tesseract OCR → row-preserving text → rule-based extractor (60+ lab aliases, blood/urine section awareness, unit conversion, plausibility checks) → Ollama JSON extractor fills gaps, every AI value checked against the source text |
| 2 | **Generative AI report explanation** | MedGemma 4B (Ollama) writes a structured, cited explanation: summary, abnormal findings, what the risk scores mean, next steps, questions for the doctor. Template fallback if Ollama is off |
| 3 | **RAG** | LangChain · MedEmbed embeddings (Hugging Face) · ChromaDB + BM25 hybrid search · Reciprocal Rank Fusion · MedCPT cross-encoder re-ranking · curated medical knowledge base with references |
| 4 | **Explainable AI (SHAP)** | TreeExplainer (Random Forests) and LinearExplainer (Logistic Regression), per-prediction bar chart + global importance |
| 5 | **Improved web app** | Login/register, dashboard with history, report workflow, manual prediction with partial data, streaming chatbot with sources, SQLite storage |

---

## 🧠 Model choices (small models only)

| Role | Model | Size | Why |
|---|---|---|---|
| Chat + report explanation | **`medgemma:4b`** (Google MedGemma, Gemma 3 tuned on medical text) | ~3.3 GB | Medically literate, small enough for a laptop |
| Field extraction (JSON) | **`qwen2.5:3b`** | ~1.9 GB | Very reliable at schema-constrained JSON output |
| Embeddings | **`abhinand/MedEmbed-small-v0.1`** | 33 M params | bge-small fine-tuned for clinical retrieval |
| Re-ranker | **`ncbi/MedCPT-Cross-Encoder`** | 110 M params | Trained by NCBI on PubMed search logs |

If `medgemma:4b` isn't pulled, the app automatically falls back to `qwen2.5:3b` → `llama3.2:3b` → `gemma3:4b`. Change anything in `.env`.

---

## ⚙️ Setup

**Requirements:** Python 3.10+, about 8 GB RAM (16 GB is more comfortable), and about 7 GB free disk space for the models.

### 1. Python packages
```bash
python -m venv venv
venv\Scripts\activate            # Windows   |  source venv/bin/activate  (Linux/Mac)
pip install -r requirements.txt
```

### 2. Tesseract OCR (for scanned reports and photos)
- **Windows:** install from https://github.com/UB-Mannheim/tesseract/wiki, then put this line in `.env`:
  `TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe`
- **Ubuntu:** `sudo apt install tesseract-ocr`
- **Mac:** `brew install tesseract`

### 3. Ollama + models
Install Ollama from https://ollama.com, then:
```bash
ollama pull medgemma:4b
ollama pull qwen2.5:3b
```

### 4. Run
```bash
cp .env.example .env            # optional
python -m rag.ingest            # optional — builds the vector DB now (otherwise it builds on first use)
python application.py           # → http://127.0.0.1:5000
```
The first run downloads the embedding and re-ranker models from Hugging Face (about 0.6 GB).

### 5. Try it
Register an account, open **Upload Report**, and use the files in `sample_reports/` (a digital PDF, a scanned PDF, a phone photo, an SI-unit report, and an ECG/TMT report — all fictional patients). Regenerate them with `python scripts/make_sample_reports.py`.

### 6. Tests
```bash
python -m pytest -q tests/       # 16 tests; no Ollama or internet needed (LLM is mocked)
```

---

## 🔄 How a report flows through the system

```
PDF / image
  └─ document_loader   digital text?  → yes: PyMuPDF words → rows
                                       → no : render 300 DPI → OpenCV → Tesseract → rows (+confidence)
  └─ rule_extractor    aliases + sections (urine vs blood) + units (mmol/L, µmol/L, g/L, ×10³) + limits
  └─ llm_extractor     Ollama JSON schema for missing fields → grounding check against text
  └─ mapper            canonical labs → model inputs (BMI from ht/wt, A/G ratio, urea from BUN, FBS>120 …)
                       + readiness per disease (complete / partial / insufficient)
  └─ user reviews & edits values
  └─ predictor         probability + SHAP; missing inputs marginalised over training data
  └─ report_explainer  RAG context for abnormal values & diseases → MedGemma → cited explanation
  └─ chatbot           conversational RAG with the report as context
```

### Handling missing inputs
Reports rarely contain every model input (for example skin-fold thickness, or treadmill-test values). Instead of guessing one default value, DocFlex fills the missing inputs with 120 real rows from the training data, predicts each one, and **averages** the results. It also reports an **uncertainty** range and marks those features as "estimated" in the SHAP chart.

### RAG design
- **Knowledge base** (`knowledge_base/*.md`): 9 curated guides covering diabetes, heart disease, ECG/TMT, CKD, liver disease, lab reference ranges, how to read SHAP and risk scores, lifestyle, and red-flag symptoms. Each guide cites its sources (ADA, WHO, AHA, NHLBI, KDIGO, NIDDK, MedlinePlus). **Drop extra PDFs** (WHO/ICMR/KDIGO guidelines) into `knowledge_base/pdfs/`; they are indexed automatically.
- **Chunking:** Markdown-header-aware splitting keeps each chunk inside one topic. Every chunk is prefixed with its heading path ("CKD > Stages by eGFR") before embedding.
- **Hybrid search:** dense vectors understand meaning; BM25 catches exact lab abbreviations such as SGPT, HbA1c and eGFR. A synonym expander maps SGPT⇄ALT, FBS⇄fasting glucose, KFT⇄kidney function, and so on.
- **Fusion + re-ranking:** Reciprocal Rank Fusion with a disease-aware boost, then the MedCPT cross-encoder picks the final top 5 chunks.
- The index **auto-rebuilds** whenever the knowledge base or embedding model changes (content fingerprint).
- If the embedding model can't load, retrieval falls back to BM25-only instead of failing.

### Safety
- Emergency-symptom guardrail (prepends 112/108 advice).
- The system prompt forbids diagnosing, prescribing or inventing values.
- AI-extracted values that don't appear in the report are rejected.
- Every answer cites its sources and carries a disclaimer.

---

## 🐞 Bugs fixed from the 6th-semester version
1. **Liver model was being fed the wrong columns.** The ILPD CSV header is shifted: the column named `tot_proteins` actually holds alkaline phosphatase, `albumin` holds SGPT, `ag_ratio` holds SGOT, `sgpt` holds total protein, `sgot` holds albumin, and `alkphos` holds the A/G ratio. The old form sent each value into the column with its literal name, so the model received (for example) ALP = 200 as an A/G ratio. `core/feature_schema.py` now routes every value to the column the model was actually trained on.
2. **Kidney RBC was inverted.** In the dataset `Rbc = 1` means *normal* (all 47 rows with `Rbc = 0` are CKD). The old form sent `Normal = 0`.
3. **Model folder path.** The code loaded `models/` but the folder is `Models/`, which breaks on Linux and Mac. This is now case-insensitive.

---

## 📁 Project structure
```
application.py            entry point
config.py                 all settings (env-overridable)
core/        feature_schema.py · predictor.py (probability, SHAP, marginalisation) · doctors.py
extraction/  document_loader.py (PDF/OCR) · lab_catalog.py · rule_extractor.py · mapper.py · pipeline.py
rag/         embeddings.py · ingest.py · retriever.py · medical_terms.py
genai/       llm.py (Ollama) · llm_extractor.py · report_explainer.py · chatbot.py · prompts.py · safety.py
webapp/      __init__.py (factory, auth) · db.py (SQLite) · routes/{auth,pages,api}.py
templates/   base · auth · dashboard · predict · report · chat · about
static/      css/style.css · js/{common,report,chat}.js
knowledge_base/  curated medical guides (+ pdfs/ for your own PDFs)
sample_reports/  demo reports · scripts/make_sample_reports.py
Models/ Datasets/ NoteBooks/   from v1
tests/test_docflex.py
```

## 🔌 Main API endpoints
`POST /api/reports/upload` · `POST /api/reports/<id>/predict` · `POST /api/reports/<id>/explain` (SSE stream) · `POST /api/predict/<disease>` · `POST /api/predictions/<id>/explain` (SSE) · `POST /api/chat` (SSE) · `GET /api/importance/<disease>` · `GET /api/health`. The old `POST /predict/<disease>` endpoint still works.

## ⚠️ Limitations
- The models inherit the limits of their datasets (for example, Pima = women of Pima heritage only; heart-dataset cholesterol zeros; ILPD class imbalance). These are explained in the app.
- OCR quality depends on the scan. Always review the extracted values before predicting.
- This is an educational project, not a medical device.

## 👨‍💻 Author
Manendra Singh Rathore — LNMIIT Jaipur
