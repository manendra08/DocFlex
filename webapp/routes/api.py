"""JSON + Server-Sent-Events API used by the front-end."""
import json
import logging
import uuid

from flask import Blueprint, request, jsonify, g, Response, stream_with_context
from werkzeug.utils import secure_filename

from config import config
from core.doctors import DOCTORS
from core.feature_schema import DISEASES, schema_json, fields_for, flag_value
from webapp import db, login_required

log = logging.getLogger(__name__)
bp = Blueprint("api", __name__)


def _predictor():
    from core.predictor import DiseasePredictor
    return DiseasePredictor.get()


def _retriever():
    from rag.retriever import MedicalRetriever
    return MedicalRetriever.get()


def sse(events):
    """Wrap a generator of dicts as text/event-stream."""
    def gen():
        try:
            for ev in events:
                yield f"data: {json.dumps(ev, default=str)}\n\n"
        except Exception as e:
            log.exception("stream failed")
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
    return Response(stream_with_context(gen()), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _save_prediction(result, report_id=None):
    pid = db.execute("INSERT INTO predictions (user_id, report_id, disease, probability, risk, result, created_at) "
                     "VALUES (?,?,?,?,?,?,?)",
                     (g.user["id"], report_id, result["disease"], result["probability"], result["risk"],
                      db.dumps(result), db.now()))
    result["id"] = pid
    return result


# ───────────────────────── status / schema ─────────────────────────
@bp.get("/api/health")
def health():
    from genai import llm
    from rag.retriever import MedicalRetriever
    rag = MedicalRetriever._instance.info() if MedicalRetriever._instance else {"loaded": False}
    return jsonify({"llm": llm.status(), "rag": rag, "embedding_model": config.EMBED_MODEL,
                    "reranker_model": config.RERANK_MODEL})


@bp.get("/api/schema")
def schema():
    return jsonify(schema_json())


@bp.get("/api/importance/<disease>")
@login_required
def importance(disease):
    if disease not in DISEASES:
        return jsonify({"error": "unknown disease"}), 404
    return jsonify(_predictor().global_importance(disease))


# ───────────────────────── manual prediction ─────────────────────────
@bp.post("/api/predict/<disease>")
@login_required
def predict(disease):
    if disease not in DISEASES:
        return jsonify({"error": "unknown disease"}), 404
    payload = request.get_json(silent=True) or {}
    payload = payload.get("values", payload)
    if not any(str(v).strip() for v in payload.values() if v is not None):
        return jsonify({"error": "Please enter at least one value."}), 400
    try:
        res = _predictor().predict(disease, payload, explain=True, allow_missing=True)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    res["doctors"] = DOCTORS[disease] if res["risk"] else []
    return jsonify(_save_prediction(res))


@bp.post("/predict/<disease>")
@login_required
def legacy_predict(disease):
    """Backwards-compatible endpoint of the 6th-semester app."""
    if disease not in DISEASES:
        return jsonify({"error": "unknown disease"}), 404
    try:
        res = _predictor().predict(disease, request.get_json(silent=True) or {}, explain=False)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify({"risk": res["risk"], "probability": res["probability"],
                    "doctors": DOCTORS[disease] if res["risk"] else []})


def _measurements_from_prediction(res):
    out = {}
    for i in res["inputs"]:
        if i["value"] is None:
            continue
        out[f"{res['disease']}.{i['key']}"] = {"label": i["label"], "value": i["value"], "unit": i["unit"],
                                               "flag": i["flag"], "normal": i["normal"]}
    return out


@bp.post("/api/predictions/<int:pid>/explain")
@login_required
def explain_prediction(pid):
    row = db.query("SELECT * FROM predictions WHERE id = ? AND user_id = ?", (pid, g.user["id"]), one=True)
    if not row:
        return jsonify({"error": "not found"}), 404
    res = db.loads(row["result"])
    from genai.report_explainer import explain_stream
    return sse(explain_stream(_retriever(), _measurements_from_prediction(res), [res]))


# ───────────────────────── reports ─────────────────────────
def _allowed(name):
    return "." in name and name.rsplit(".", 1)[1].lower() in config.ALLOWED_EXTENSIONS


@bp.post("/api/reports/upload")
@login_required
def upload_report():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify({"error": "Please choose a file."}), 400
    if not _allowed(f.filename):
        return jsonify({"error": "Unsupported file. Upload a PDF, JPG, PNG or TIFF."}), 400
    data = f.read()
    if not data:
        return jsonify({"error": "The file is empty."}), 400
    name = secure_filename(f.filename) or "report"
    folder = config.UPLOAD_DIR / str(g.user["id"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{uuid.uuid4().hex[:10]}_{name}"
    path.write_bytes(data)
    try:
        from extraction.pipeline import process_report
        result = process_report(data, name, use_llm=config.USE_LLM_EXTRACTION and request.form.get("use_llm", "1") == "1")
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        log.exception("report processing failed")
        return jsonify({"error": f"Could not read this file: {e}"}), 500
    text = result.pop("text", "")
    rid = db.execute("INSERT INTO reports (user_id, filename, stored_path, method, extraction, raw_text, created_at) "
                     "VALUES (?,?,?,?,?,?,?)",
                     (g.user["id"], name, str(path), result["document"]["method"], db.dumps(result), text, db.now()))
    result["id"] = rid
    result["text_preview"] = text[:6000]
    result["predictions"] = []
    return jsonify(result)


def _own_report(rid):
    return db.query("SELECT * FROM reports WHERE id = ? AND user_id = ?", (rid, g.user["id"]), one=True)


def _report_predictions(rid):
    rows = db.query("SELECT * FROM predictions WHERE report_id = ? ORDER BY id DESC", (rid,))
    latest = {}
    for r in rows:
        latest.setdefault(r["disease"], {**db.loads(r["result"]), "id": r["id"]})
    return [latest[d] for d in DISEASES if d in latest]


@bp.get("/api/reports/<int:rid>")
@login_required
def get_report(rid):
    r = _own_report(rid)
    if not r:
        return jsonify({"error": "not found"}), 404
    data = db.loads(r["extraction"], {})
    data.update(id=r["id"], filename=r["filename"], created_at=r["created_at"],
                text_preview=(r["raw_text"] or "")[:6000], explanation=r["explanation"],
                predictions=_report_predictions(rid))
    return jsonify(data)


@bp.post("/api/reports/<int:rid>/predict")
@login_required
def predict_report(rid):
    r = _own_report(rid)
    if not r:
        return jsonify({"error": "not found"}), 404
    body = request.get_json(silent=True) or {}
    inputs = body.get("inputs", {})
    diseases = [d for d in body.get("diseases", list(inputs)) if d in DISEASES]
    if not diseases:
        return jsonify({"error": "Select at least one disease to assess."}), 400
    results, errors = [], {}
    for d in diseases:
        vals = {k: v for k, v in (inputs.get(d) or {}).items() if v not in (None, "")}
        if not vals:
            errors[d] = "No values available."
            continue
        try:
            res = _predictor().predict(d, vals, explain=True, allow_missing=True)
            res["doctors"] = DOCTORS[d] if res["risk"] else []
            res["origins"] = (body.get("origins") or {}).get(d, {})
            results.append(_save_prediction(res, rid))
        except ValueError as e:
            errors[d] = str(e)
    return jsonify({"predictions": results, "errors": errors})


@bp.post("/api/reports/<int:rid>/explain")
@login_required
def explain_report(rid):
    r = _own_report(rid)
    if not r:
        return jsonify({"error": "not found"}), 404
    data = db.loads(r["extraction"], {})
    preds = _report_predictions(rid)
    from genai.report_explainer import explain_stream

    def events():
        text = []
        for ev in explain_stream(_retriever(), data.get("measurements", {}), preds):
            if ev["type"] == "token":
                text.append(ev["text"])
            if ev["type"] == "done":
                db.execute("UPDATE reports SET explanation = ? WHERE id = ?", ("".join(text), rid))
            yield ev
    return sse(events())


@bp.delete("/api/reports/<int:rid>")
@login_required
def delete_report(rid):
    r = _own_report(rid)
    if not r:
        return jsonify({"error": "not found"}), 404
    db.execute("UPDATE chats SET report_id = NULL WHERE report_id = ?", (rid,))
    db.execute("DELETE FROM predictions WHERE report_id = ?", (rid,))
    db.execute("DELETE FROM reports WHERE id = ?", (rid,))
    try:
        from pathlib import Path
        Path(r["stored_path"]).unlink(missing_ok=True)
    except Exception:
        pass
    return jsonify({"ok": True})


# ───────────────────────── chatbot ─────────────────────────
def _report_context(rid):
    if not rid:
        return "", []
    r = _own_report(rid)
    if not r:
        return "", []
    from genai.report_explainer import patient_block
    data = db.loads(r["extraction"], {})
    preds = _report_predictions(rid)
    return patient_block(data.get("measurements", {}), preds), [p["disease"] for p in preds]


@bp.post("/api/chat")
@login_required
def chat():
    body = request.get_json(silent=True) or {}
    message = (body.get("message") or "").strip()
    if not message:
        return jsonify({"error": "Empty message."}), 400
    if len(message) > 2000:
        return jsonify({"error": "Message too long (max 2000 characters)."}), 400
    chat_id = body.get("chat_id")
    report_id = body.get("report_id") or None
    if chat_id:
        c = db.query("SELECT * FROM chats WHERE id = ? AND user_id = ?", (chat_id, g.user["id"]), one=True)
        if not c:
            return jsonify({"error": "chat not found"}), 404
        report_id = c["report_id"]
    else:
        if report_id and not _own_report(report_id):
            report_id = None
        title = message[:60] + ("…" if len(message) > 60 else "")
        chat_id = db.execute("INSERT INTO chats (user_id, report_id, title, created_at) VALUES (?,?,?,?)",
                             (g.user["id"], report_id, title, db.now()))
    history = [{"role": m["role"], "content": m["content"]} for m in
               db.query("SELECT role, content FROM messages WHERE chat_id = ? ORDER BY id", (chat_id,))]
    db.execute("INSERT INTO messages (chat_id, role, content, created_at) VALUES (?,?,?,?)",
               (chat_id, "user", message, db.now()))
    report_ctx, diseases = _report_context(report_id)
    from genai.chatbot import answer_stream

    def events():
        yield {"type": "chat", "chat_id": chat_id, "report_id": report_id}
        text, sources = [], []
        for ev in answer_stream(_retriever(), message, history, report_ctx, diseases):
            if ev["type"] == "token":
                text.append(ev["text"])
            elif ev["type"] == "sources":
                sources = ev["sources"]
            elif ev["type"] in ("done", "error"):
                content = "".join(text) or ev.get("message", "")
                db.execute("INSERT INTO messages (chat_id, role, content, sources, created_at) VALUES (?,?,?,?,?)",
                           (chat_id, "assistant", content, db.dumps(sources), db.now()))
            yield ev
    return sse(events())


@bp.get("/api/chats/<int:cid>")
@login_required
def chat_messages(cid):
    c = db.query("SELECT * FROM chats WHERE id = ? AND user_id = ?", (cid, g.user["id"]), one=True)
    if not c:
        return jsonify({"error": "not found"}), 404
    msgs = [{"role": m["role"], "content": m["content"], "sources": db.loads(m["sources"], [])}
            for m in db.query("SELECT * FROM messages WHERE chat_id = ? ORDER BY id", (cid,))]
    rep = _own_report(c["report_id"]) if c["report_id"] else None
    return jsonify({"id": cid, "title": c["title"], "report_id": c["report_id"],
                    "report_name": rep["filename"] if rep else None, "messages": msgs})


@bp.delete("/api/chats/<int:cid>")
@login_required
def delete_chat(cid):
    c = db.query("SELECT 1 FROM chats WHERE id = ? AND user_id = ?", (cid, g.user["id"]), one=True)
    if not c:
        return jsonify({"error": "not found"}), 404
    db.execute("DELETE FROM messages WHERE chat_id = ?", (cid,))
    db.execute("DELETE FROM chats WHERE id = ?", (cid,))
    return jsonify({"ok": True})
