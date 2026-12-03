"""Loading the saved model and making predictions (single student or a whole CSV)."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from . import config

REQUIRED_BATCH_COLUMNS = ["G1", "G2", "absences", "studytime", "failures"]


def load_artifacts(retrain_if_needed: bool = True):
    """
    Return (model, metadata). If the files are missing or were created with an
    incompatible scikit-learn version, retrain automatically (takes ~1 minute).
    """
    try:
        model = joblib.load(config.MODEL_PATH)
        meta = json.loads(config.METADATA_PATH.read_text())
        return model, meta
    except Exception:
        if not retrain_if_needed:
            raise
        from . import train  # imported lazily: heavy
        train.main()
        model = joblib.load(config.MODEL_PATH)
        meta = json.loads(config.METADATA_PATH.read_text())
        return model, meta


def prepare_input(rows: pd.DataFrame, defaults: dict) -> pd.DataFrame:
    """
    Make any user-supplied frame look exactly like the training data:
    all 32 raw columns, in the same order, with correct dtypes.
    Missing columns are filled with training-set defaults (median / mode).
    """
    df = rows.copy()
    for col in config.RAW_FEATURES:
        if col not in df.columns:
            df[col] = defaults[col]
    df = df[config.RAW_FEATURES]
    for col in config.NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    for col in config.CATEGORICAL_FEATURES:
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
        df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    return df


def validate_batch(df: pd.DataFrame):
    """
    Check an uploaded CSV. Returns (errors, warnings, bad_rows_mask).
    Errors stop the prediction; warnings are shown but do not.
    """
    errors, warnings = [], []
    missing_req = [c for c in REQUIRED_BATCH_COLUMNS if c not in df.columns]
    if missing_req:
        errors.append(f"Missing required column(s): {', '.join(missing_req)}")
        return errors, warnings, pd.Series(False, index=df.index)

    bad = pd.Series(False, index=df.index)
    for col in config.RAW_FEATURES:
        if col not in df.columns:
            continue
        label, kind, opts, _, _ = config.FEATURE_SPEC[col]
        if kind == "int":
            num = pd.to_numeric(df[col], errors="coerce")
            invalid = num.isna() | (num < opts[0]) | (num > opts[1])
            if col in REQUIRED_BATCH_COLUMNS:
                bad |= invalid
            elif invalid.any():
                warnings.append(f"'{col}': {int(invalid.sum())} value(s) outside {opts[0]}-{opts[1]} "
                                "or non-numeric; they will be replaced by the training default.")
        else:
            invalid = df[col].notna() & ~df[col].astype(str).str.strip().isin(opts)
            if invalid.any():
                warnings.append(f"'{col}': {int(invalid.sum())} unknown value(s) (allowed: {opts}); "
                                "they will be treated as missing.")
    absent = [c for c in config.RAW_FEATURES if c not in df.columns]
    if absent:
        warnings.append(f"{len(absent)} optional column(s) not supplied; training defaults are used: "
                        f"{', '.join(absent)}")
    if bad.any():
        warnings.append(f"{int(bad.sum())} row(s) have invalid values in required columns and are skipped.")
    return errors, warnings, bad


def predict_frame(model, rows: pd.DataFrame, defaults: dict) -> pd.DataFrame:
    """Return class name, confidence and one probability column per class."""
    X = prepare_input(rows, defaults)
    proba = model.predict_proba(X)
    pred = proba.argmax(axis=1)
    out = pd.DataFrame(proba, columns=[f"P({c})" for c in config.CLASS_NAMES], index=rows.index)
    out.insert(0, "Predicted category", [config.CLASS_NAMES[i] for i in pred])
    out.insert(1, "Confidence", proba.max(axis=1))
    return out


def predict_one(model, profile: dict, defaults: dict):
    """Predict for a single student dictionary. Returns (class_index, probabilities array)."""
    proba = model.predict_proba(prepare_input(pd.DataFrame([profile]), defaults))[0]
    return int(proba.argmax()), proba


def template_csv(defaults: dict, n: int = 3) -> str:
    """A small example CSV the user can download, edit and upload."""
    cols = REQUIRED_BATCH_COLUMNS + ["higher", "age", "sex", "school"]
    examples = pd.DataFrame([
        {"G1": 6, "G2": 5, "absences": 12, "studytime": 1, "failures": 1, "higher": "yes", "age": 17, "sex": "M", "school": "GP"},
        {"G1": 11, "G2": 11, "absences": 4, "studytime": 2, "failures": 0, "higher": "yes", "age": 16, "sex": "F", "school": "GP"},
        {"G1": 16, "G2": 17, "absences": 0, "studytime": 3, "failures": 0, "higher": "yes", "age": 17, "sex": "F", "school": "MS"},
    ]).head(n)[cols]
    return examples.to_csv(index=False)
