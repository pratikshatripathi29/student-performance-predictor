"""Run with:  pytest -q"""
import numpy as np
import pandas as pd
import pytest

from src import config
from src.data import load_dataset, make_label
from src.features import add_features
from src.predict import (load_artifacts, predict_frame, predict_one,
                         template_csv, validate_batch)
from src.recommend import rule_based, what_if


@pytest.fixture(scope="module")
def artifacts():
    return load_artifacts()


def test_label_thresholds():
    assert list(make_label([0, 9, 10, 13, 14, 20])) == [0, 0, 1, 1, 2, 2]


def test_no_target_leakage():
    X, y, _ = load_dataset()
    assert config.TARGET_SOURCE not in X.columns
    assert len(X) == len(y)


def test_engineered_features_row_wise():
    X, _, _ = load_dataset()
    full = add_features(X)
    single = add_features(X.iloc[[5]])
    pd.testing.assert_series_equal(full.iloc[5], single.iloc[0], check_names=False)


def test_predict_one_probabilities_sum_to_one(artifacts):
    model, meta = artifacts
    idx, p = predict_one(model, {"G1": 8, "G2": 7, "absences": 10, "studytime": 1, "failures": 1}, meta["defaults"])
    assert idx in (0, 1, 2)
    assert p.shape == (3,) and abs(p.sum() - 1) < 1e-6


def test_obvious_students(artifacts):
    model, meta = artifacts
    weak, _ = predict_one(model, {"G1": 4, "G2": 3, "absences": 15, "studytime": 1, "failures": 2}, meta["defaults"])
    strong, _ = predict_one(model, {"G1": 17, "G2": 18, "absences": 0, "studytime": 3, "failures": 0}, meta["defaults"])
    assert weak == 0 and strong == 2


def test_batch_validation_and_prediction(artifacts):
    model, meta = artifacts
    import io
    df = pd.read_csv(io.StringIO(template_csv(meta["defaults"])))
    errors, warns, bad = validate_batch(df)
    assert not errors and not bad.any()
    out = predict_frame(model, df, meta["defaults"])
    assert len(out) == len(df)
    errors, _, _ = validate_batch(df.drop(columns=["G2"]))
    assert errors


def test_invalid_rows_flagged():
    df = pd.DataFrame({"G1": [10, 99], "G2": [10, 10], "absences": [1, 1], "studytime": [2, 2], "failures": [0, 0]})
    _, _, bad = validate_batch(df)
    assert list(bad) == [False, True]


def test_recommendations_run(artifacts):
    model, meta = artifacts
    profile = {"G1": 8, "G2": 6, "absences": 14, "studytime": 1, "failures": 1, "higher": "no", "schoolsup": "no"}
    idx, _ = predict_one(model, profile, meta["defaults"])
    assert rule_based(profile, idx)
    assert isinstance(what_if(model, profile, meta["defaults"]), list)
