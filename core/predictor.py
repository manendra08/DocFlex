"""
Loads the four trained models once and serves predictions with
probabilities + SHAP explanations.

Missing inputs (common when values come from an uploaded report) are
handled by *marginalisation*: instead of plugging in one arbitrary default,
we fill the missing columns with many real rows sampled from the training
data and average the model's output. The result is the expected risk given
only what we actually know, and the imputed features are reported to the UI.
"""
import logging
import threading
import warnings

import joblib
import numpy as np
import pandas as pd

from config import config
from core.feature_schema import DISEASES, fields_for, coerce_value, flag_value

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)

N_MARGINAL_SAMPLES = 120     # rows used to marginalise missing inputs
N_SHAP_SAMPLES = 40          # subset of those rows used for SHAP averaging


def _load(name):
    return joblib.load(config.MODELS_DIR / name)


class DiseasePredictor:
    _instance = None
    _lock = threading.Lock()

    @classmethod
    def get(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.models = {
            "diabetes": _load("diabetes.pkl"),
            "heart": _load("heart.pkl"),
            "kidney": _load("kidney.pkl"),
            "liver": _load("liver.pkl"),
        }
        self.diabetes_scaler = _load("diabetes_scaler.pkl")
        self.heart_scaler = _load("heart_scaler.pkl")
        self.heart_encoders = _load("heart_label_encoders.pkl")
        self.kidney_scaler = _load("kidney_scaler.pkl")
        self.liver_pre = _load("liver_preprocessor.pkl")
        self.background = self._load_backgrounds()
        self._explainers = {}
        self._rng = np.random.default_rng(42)

    # ───────────────────────── background data ─────────────────────────
    def _load_backgrounds(self):
        """Training data in *semantic* (form-key) space, cleaned like the notebooks."""
        bg = {}
        ds = config.DATASETS_DIR

        d = pd.read_csv(ds / "diabetes.csv")
        for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
            d[col] = d[col].replace(0, np.nan).fillna(d[col].replace(0, np.nan).median())
        bg["diabetes"] = self._to_semantic("diabetes", d)

        h = pd.read_csv(ds / "heart.csv")
        h["FastingBS"] = h["FastingBS"].astype(str)
        bg["heart"] = self._to_semantic("heart", h)

        k = pd.read_csv(ds / "kidney.csv")
        k["Rbc"] = k["Rbc"].round().astype(int).astype(str)
        k["Htn"] = k["Htn"].round().astype(int).astype(str)
        bg["kidney"] = self._to_semantic("kidney", k)

        lv = pd.read_csv(ds / "liver.csv")
        lv["alkphos"] = lv["alkphos"].fillna(lv["alkphos"].median())
        bg["liver"] = self._to_semantic("liver", lv)
        return bg

    @staticmethod
    def _to_semantic(disease, df):
        cols = {f.model_col: f.key for f in fields_for(disease)}
        return df[list(cols)].rename(columns=cols).reset_index(drop=True)

    def defaults(self, disease):
        """Typical value per field (median / mode) — used to pre-fill forms."""
        out = {}
        for f in fields_for(disease):
            s = self.background[disease][f.key]
            out[f.key] = s.mode().iloc[0] if f.kind == "cat" else round(float(s.median()), 3)
        return out

    # ───────────────────────── model matrices ─────────────────────────
    def _matrix(self, disease, sem: pd.DataFrame):
        """Semantic DataFrame → the exact numeric matrix the model expects."""
        if disease == "diabetes":
            X = sem.rename(columns={f.key: f.model_col for f in fields_for(disease)})
            X = X[list(self.diabetes_scaler.feature_names_in_)].astype(float)
            return self.diabetes_scaler.transform(X)
        if disease == "heart":
            enc = self.heart_encoders
            X = pd.DataFrame({
                "Age": sem["age"].astype(float),
                "RestingBP": sem["resting_bp"].astype(float),
                "Cholesterol": sem["cholesterol"].astype(float),
                "FastingBS": sem["fasting_bs"].astype(int),
                "MaxHR": sem["max_hr"].astype(float),
                "Oldpeak": sem["oldpeak"].astype(float),
                "Sex_en": enc["Sex"].transform(sem["sex"]),
                "ChestPainType_en": enc["ChestPainType"].transform(sem["chest_pain"]),
                "RestingECG_en": enc["RestingECG"].transform(sem["resting_ecg"]),
                "ExerciseAngina_en": enc["ExerciseAngina"].transform(sem["exercise_angina"]),
                "ST_Slope_en": enc["ST_Slope"].transform(sem["st_slope"]),
            })
            return self.heart_scaler.transform(X)
        if disease == "kidney":
            X = sem.rename(columns={f.key: f.model_col for f in fields_for(disease)})
            X = X[list(self.kidney_scaler.feature_names_in_)].astype(float)
            return self.kidney_scaler.transform(X)
        if disease == "liver":
            X = sem.rename(columns={f.key: f.model_col for f in fields_for(disease)})
            X = X[list(self.liver_pre.feature_names_in_)]
            for c in X.columns:
                if c != "gender":
                    X[c] = X[c].astype(float)
            return self.liver_pre.transform(X)
        raise KeyError(disease)

    def _matrix_feature_keys(self, disease):
        """Semantic key for every column of the model matrix (for SHAP)."""
        if disease == "heart":
            return ["age", "resting_bp", "cholesterol", "fasting_bs", "max_hr", "oldpeak",
                    "sex", "chest_pain", "resting_ecg", "exercise_angina", "st_slope"]
        if disease == "liver":
            back = {f.model_col: f.key for f in fields_for("liver")}
            return [back[n.split("__", 1)[1].replace("gender_Male", "gender")]
                    for n in self.liver_pre.get_feature_names_out()]
        cols = (self.diabetes_scaler if disease == "diabetes" else self.kidney_scaler).feature_names_in_
        back = {f.model_col: f.key for f in fields_for(disease)}
        return [back[c] for c in cols]

    # ───────────────────────── SHAP ─────────────────────────
    def _explainer(self, disease):
        if disease not in self._explainers:
            import shap
            model = self.models[disease]
            if disease == "kidney":  # linear model → exact LinearExplainer
                bg = self._matrix("kidney", self.background["kidney"])
                masker = shap.maskers.Independent(bg, max_samples=len(bg))
                self._explainers[disease] = ("logit", shap.LinearExplainer(model, masker))
            else:                    # random forests → exact TreeExplainer
                self._explainers[disease] = ("probability", shap.TreeExplainer(model))
        return self._explainers[disease]

    def _shap(self, disease, X):
        space, exp = self._explainer(disease)
        vals = exp.shap_values(X)
        base = exp.expected_value
        vals = np.asarray(vals)
        if vals.ndim == 3:          # (n, features, classes) → positive class
            vals = vals[:, :, 1]
        base = np.asarray(base).reshape(-1)
        base = float(base[1] if base.size > 1 else base[0])
        return space, base, vals

    # ───────────────────────── public API ─────────────────────────
    def validate(self, disease, payload: dict):
        """Coerce payload → (values dict with None for missing, errors list)."""
        values, errors = {}, []
        for f in fields_for(disease):
            try:
                values[f.key] = coerce_value(f, payload.get(f.key))
            except ValueError as e:
                errors.append(str(e))
                values[f.key] = None
        return values, errors

    def predict(self, disease, payload: dict, explain=True, allow_missing=False):
        if disease not in DISEASES:
            raise KeyError(f"Unknown disease '{disease}'")
        values, errors = self.validate(disease, payload)
        if errors:
            raise ValueError("; ".join(errors))
        missing = [k for k, v in values.items() if v is None]
        if missing and not allow_missing:
            raise ValueError("Missing values: " + ", ".join(missing))

        spec = DISEASES[disease]
        bg = self.background[disease]
        if missing:
            idx = self._rng.choice(len(bg), size=min(N_MARGINAL_SAMPLES, len(bg)), replace=False)
            sem = bg.iloc[idx].copy().reset_index(drop=True)
            for k, v in values.items():
                if v is not None:
                    sem[k] = v
        else:
            sem = pd.DataFrame([values])

        X = self._matrix(disease, sem)
        model = self.models[disease]
        probs = model.predict_proba(X)[:, 1]
        prob = float(probs.mean())
        prob_spread = float(np.percentile(probs, 90) - np.percentile(probs, 10)) if missing else 0.0
        risk = int(prob >= 0.5)

        result = {
            "disease": disease,
            "title": spec["title"],
            "model": spec["model_name"],
            "risk": risk,
            "probability": round(prob, 4),
            "risk_level": risk_level(prob),
            "label": spec["positive_label"] if risk else spec["negative_label"],
            "inputs": self._describe_inputs(disease, values),
            "imputed": missing,
            "uncertainty": round(prob_spread, 3),
        }
        if explain:
            try:
                result["shap"] = self._explain(disease, X, sem, values, missing)
            except Exception as e:  # never let XAI break a prediction
                log.exception("SHAP failed")
                result["shap"] = {"error": str(e)}
        return result

    def _explain(self, disease, X, sem, values, missing):
        if len(X) > N_SHAP_SAMPLES:
            X = X[:N_SHAP_SAMPLES]
        space, base, vals = self._shap(disease, X)
        mean_vals = vals.mean(axis=0)
        keys = self._matrix_feature_keys(disease)
        fmap = {f.key: f for f in fields_for(disease)}
        total = float(np.abs(mean_vals).sum()) or 1.0
        contrib = []
        for k, v in zip(keys, mean_vals):
            f = fmap[k]
            contrib.append({
                "feature": k,
                "label": f.label,
                "value": values.get(k),
                "display_value": _display(f, values.get(k)),
                "unit": f.unit,
                "shap": round(float(v), 5),
                "share": round(abs(float(v)) / total * 100, 1),
                "direction": "increases" if v > 0 else "decreases",
                "imputed": k in missing,
                "flag": flag_value(f, values.get(k)),
            })
        contrib.sort(key=lambda c: abs(c["shap"]), reverse=True)
        return {
            "space": space,          # "probability" (trees) or "logit" (logistic regression)
            "base_value": round(base, 4),
            "contributions": contrib,
            "method": "TreeExplainer" if space == "probability" else "LinearExplainer",
        }

    def _describe_inputs(self, disease, values):
        out = []
        for f in fields_for(disease):
            v = values.get(f.key)
            out.append({"key": f.key, "label": f.label, "value": v, "display_value": _display(f, v),
                        "unit": f.unit, "flag": flag_value(f, v), "normal": f.normal})
        return out

    def global_importance(self, disease):
        """Mean |SHAP| over a sample of the training data (model-level view)."""
        bg = self.background[disease].sample(min(150, len(self.background[disease])), random_state=0)
        X = self._matrix(disease, bg)
        _, _, vals = self._shap(disease, X)
        imp = np.abs(vals).mean(axis=0)
        keys = self._matrix_feature_keys(disease)
        fmap = {f.key: f for f in fields_for(disease)}
        res = [{"feature": k, "label": fmap[k].label, "importance": round(float(i), 5)} for k, i in zip(keys, imp)]
        return sorted(res, key=lambda r: r["importance"], reverse=True)


def risk_level(p):
    if p >= 0.75:
        return "high"
    if p >= 0.5:
        return "elevated"
    if p >= 0.3:
        return "borderline"
    return "low"


def _display(f, v):
    if v is None:
        return "—"
    if f.kind == "cat":
        return dict(f.options).get(str(v), str(v))
    return f"{v:g}"
