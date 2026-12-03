"""Feature engineering + the scikit-learn preprocessing pipeline."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived columns. Every formula uses ONLY the student's own row
    (no dataset-wide statistics), so applying it is leak-free and behaves
    identically for a single student in the app.
    """
    X = X.copy()
    X["grade_avg"] = (X["G1"] + X["G2"]) / 2               # overall previous performance
    X["grade_trend"] = X["G2"] - X["G1"]                    # improving (+) or declining (-)
    X["parent_edu"] = (X["Medu"] + X["Fedu"]) / 2           # home educational background
    X["alcohol_avg"] = (X["Dalc"] * 5 + X["Walc"] * 2) / 7  # weighted weekly alcohol use
    X["social_index"] = (X["goout"] + X["freetime"]) / 2    # time spent outside study
    return X


def build_preprocessor(drop_numeric=()) -> ColumnTransformer:
    """Impute + scale numbers; impute + one-hot encode text categories."""
    numeric_cols = [c for c in config.NUMERIC_FEATURES + config.ENGINEERED_NUMERIC
                    if c not in drop_numeric]
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, config.CATEGORICAL_FEATURES),
    ])


def build_pipeline(model, drop_numeric=()) -> Pipeline:
    """feature engineering -> preprocessing -> classifier, all in one object."""
    return Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("preprocess", build_preprocessor(drop_numeric)),
        ("model", model),
    ])
