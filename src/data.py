"""Loading, cleaning and labelling the dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def load_raw(path=config.DATA_PATH) -> pd.DataFrame:
    """Read the CSV exactly as it is on disk."""
    return pd.read_csv(path)


def make_label(g3) -> np.ndarray:
    """
    Turn the final grade G3 into the three performance classes.
        0 = At Risk, 1 = Needs Improvement, 2 = Performing Well
    The thresholds come from the Portuguese grading system (pass mark = 10),
    NOT from looking at model results, so no information leaks from the
    modelling stage into the label definition.
    """
    g3 = np.asarray(g3)
    labels = np.full(g3.shape, 1, dtype=int)
    labels[g3 < config.RISK_THRESHOLD] = 0
    labels[g3 >= config.WELL_THRESHOLD] = 2
    return labels


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Light cleaning that is safe to do BEFORE the train/test split:
    strip whitespace in text columns and drop exact duplicate rows.
    Missing values are NOT filled here; the imputer inside the pipeline does
    that, so the fill values are learned from the training data only.
    """
    df = df.copy()
    for col in config.CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype("object").where(df[col].isna(), df[col].astype(str).str.strip())
    return df.drop_duplicates().reset_index(drop=True)


def load_dataset():
    """Return X (features only), y (class 0/1/2) and the cleaned full frame."""
    df = clean(load_raw())
    y = pd.Series(make_label(df[config.TARGET_SOURCE]), name="performance")
    X = df[config.RAW_FEATURES].copy()   # G3 is deliberately NOT in this list
    return X, y, df


def outlier_report(df: pd.DataFrame, columns=None) -> pd.DataFrame:
    """Count outliers per numeric column using the 1.5 * IQR rule."""
    columns = columns or config.NUMERIC_FEATURES
    rows = []
    for c in columns:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append({"column": c, "lower_bound": lo, "upper_bound": hi,
                     "n_outliers": int(((df[c] < lo) | (df[c] > hi)).sum())})
    return pd.DataFrame(rows).sort_values("n_outliers", ascending=False).reset_index(drop=True)
