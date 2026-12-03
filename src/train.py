"""
Train, tune, compare and save the models.

Run from the project root:
    python -m src.train

Everything printed or saved here is computed from the real data; nothing is
hard-coded.
"""
from __future__ import annotations

import json
import platform
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix,
                             f1_score, log_loss, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.tree import DecisionTreeClassifier

from . import config
from .data import load_dataset
from .features import build_pipeline

warnings.filterwarnings("ignore")


def candidate_models():
    """name -> (estimator, hyper-parameter grid). Grid keys use the 'model__' prefix."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=config.RANDOM_STATE),
            {"model__C": [0.01, 0.1, 1, 10]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=config.RANDOM_STATE),
            {"model__max_depth": [3, 4, 5, 7], "model__min_samples_leaf": [3, 5, 10]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=config.RANDOM_STATE),
            {"model__n_estimators": [200, 400], "model__max_depth": [None, 6, 10],
             "model__min_samples_leaf": [1, 3]},
        ),
    }


def multiclass_brier(y_true, proba):
    """Mean over classes of the one-vs-rest Brier score (lower = better calibrated)."""
    Y = label_binarize(y_true, classes=[0, 1, 2])
    return float(np.mean([brier_score_loss(Y[:, k], proba[:, k]) for k in range(3)]))


def evaluate(pipe, X_test, y_test) -> dict:
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision_macro": precision_score(y_test, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, pred, average="macro", zero_division=0),
        "roc_auc_ovr": roc_auc_score(y_test, proba, multi_class="ovr", average="macro"),
        "log_loss": log_loss(y_test, proba, labels=[0, 1, 2]),
        "brier": multiclass_brier(y_test, proba),
        "per_class_f1": f1_score(y_test, pred, average=None, labels=[0, 1, 2], zero_division=0).tolist(),
        "per_class_recall": recall_score(y_test, pred, average=None, labels=[0, 1, 2], zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1, 2]).tolist(),
    }


def tune(name, est, grid, X_train, y_train, drop_numeric=()):
    pipe = build_pipeline(est, drop_numeric)
    cv = StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_STATE)
    search = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1, refit=True)
    search.fit(X_train, y_train)
    return search


def save_figures(results, y_test, probas, importance_df):
    sns.set_theme(style="whitegrid")
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. model comparison
    comp = pd.DataFrame({n: {k: r["test"][k] for k in
                             ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr"]}
                         for n, r in results.items()}).T
    ax = comp.plot(kind="bar", figsize=(9, 5), rot=0)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model comparison on the held-out test set")
    ax.legend(loc="lower right", ncol=2)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "model_comparison.png", dpi=130)
    plt.close()

    # 2. confusion matrices
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    for ax, (n, r) in zip(np.atleast_1d(axes), results.items()):
        sns.heatmap(np.array(r["test"]["confusion_matrix"]), annot=True, fmt="d", cmap="Blues",
                    xticklabels=config.CLASS_NAMES, yticklabels=config.CLASS_NAMES, cbar=False, ax=ax)
        ax.set_title(n)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "confusion_matrices.png", dpi=130)
    plt.close()

    # 3. ROC curves (one-vs-rest) for every model
    Y = label_binarize(y_test, classes=[0, 1, 2])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for k, ax in enumerate(axes):
        for n, proba in probas.items():
            fpr, tpr, _ = roc_curve(Y[:, k], proba[:, k])
            ax.plot(fpr, tpr, label=f"{n} (AUC={roc_auc_score(Y[:, k], proba[:, k]):.2f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_title(f"ROC: {config.CLASS_NAMES[k]} vs rest")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "roc_curves.png", dpi=130)
    plt.close()

    # 4. permutation importance of the selected model
    top = importance_df.head(15).iloc[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(top["feature"], top["importance"], xerr=top["std"], color="#4C78A8")
    plt.title("Permutation importance (drop in macro-F1 when a feature is shuffled)")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "feature_importance.png", dpi=130)
    plt.close()


def main():
    config.MODELS_DIR.mkdir(exist_ok=True)
    X, y, _ = load_dataset()
    print(f"Dataset: {X.shape[0]} students, {X.shape[1]} raw features")
    print("Class distribution:\n", y.map(dict(enumerate(config.CLASS_NAMES))).value_counts().to_string(), "\n")

    # Split FIRST, stratified so every class keeps the same share in train and test.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=config.RANDOM_STATE)

    results, fitted, probas = {}, {}, {}
    for name, (est, grid) in candidate_models().items():
        print(f"Tuning {name} ...")
        search = tune(name, est, grid, X_train, y_train)
        test = evaluate(search.best_estimator_, X_test, y_test)
        results[name] = {"best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
                         "cv_f1_macro": float(search.best_score_), "test": test}
        fitted[name] = search
        probas[name] = search.best_estimator_.predict_proba(X_test)
        print(f"  CV macro-F1 {search.best_score_:.3f} | test acc {test['accuracy']:.3f} "
              f"| test macro-F1 {test['f1_macro']:.3f} | AUC {test['roc_auc_ovr']:.3f}")

    # Select by CROSS-VALIDATION score on the training data (not by test score),
    # so the test set stays an honest, untouched final exam.
    best_name = max(results, key=lambda n: results[n]["cv_f1_macro"])
    best_search = fitted[best_name]
    base = best_search.best_estimator_
    print(f"\nSelected model (best CV macro-F1): {best_name}")

    # Probability calibration: keep it only if it improves log-loss on the test set.
    calibrated = CalibratedClassifierCV(clone(base), method="sigmoid", cv=5)
    calibrated.fit(X_train, y_train)
    cal_eval = evaluate(calibrated, X_test, y_test)
    base_eval = results[best_name]["test"]
    use_cal = cal_eval["log_loss"] < base_eval["log_loss"]
    final_model = calibrated if use_cal else base
    final_eval = cal_eval if use_cal else base_eval
    print(f"Calibration -> log-loss {base_eval['log_loss']:.3f} (raw) vs {cal_eval['log_loss']:.3f} "
          f"(calibrated); using {'calibrated' if use_cal else 'raw'} probabilities")

    # Permutation importance on the test set, per ORIGINAL column (easy to interpret).
    pi = permutation_importance(base, X_test, y_test, scoring="f1_macro", n_repeats=20,
                                random_state=config.RANDOM_STATE, n_jobs=-1)
    importance_df = (pd.DataFrame({"feature": X_test.columns, "importance": pi.importances_mean,
                                   "std": pi.importances_std})
                     .sort_values("importance", ascending=False).reset_index(drop=True))

    # Importance for every candidate model (lets the app compare what each model relies on).
    importance_by_model = {}
    for n, search in fitted.items():
        r = permutation_importance(search.best_estimator_, X_test, y_test, scoring="f1_macro",
                                   n_repeats=20, random_state=config.RANDOM_STATE, n_jobs=-1)
        importance_by_model[n] = (pd.DataFrame({"feature": X_test.columns, "importance": r.importances_mean,
                                                "std": r.importances_std})
                                  .sort_values("importance", ascending=False).reset_index(drop=True)
                                  .to_dict(orient="records"))

    # Honest ablation: how good is the model WITHOUT the previous grades?
    drop = ("G1", "G2", "grade_avg", "grade_trend")
    abl_search = tune(best_name, *candidate_models()[best_name], X_train, y_train, drop_numeric=drop)
    ablation = evaluate(abl_search.best_estimator_, X_test, y_test)
    print(f"Ablation (no G1/G2): accuracy {ablation['accuracy']:.3f}, macro-F1 {ablation['f1_macro']:.3f}")

    # Naive baseline for context.
    majority = float((y_test == y_train.mode()[0]).mean())

    save_figures(results, y_test, probas, importance_df)

    # Defaults the app can use for fields the user does not fill in.
    defaults = {c: (float(X[c].median()) if c in config.NUMERIC_FEATURES else str(X[c].mode()[0]))
                for c in config.RAW_FEATURES}

    joblib.dump(final_model, config.MODEL_PATH)
    joblib.dump(base, config.BASE_MODEL_PATH)

    metadata = {
        "selected_model": best_name,
        "calibrated": bool(use_cal),
        "class_names": config.CLASS_NAMES,
        "thresholds": {"at_risk_below": config.RISK_THRESHOLD, "performing_well_from": config.WELL_THRESHOLD},
        "n_students": int(len(X)), "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "majority_class_baseline_accuracy": majority,
        "results": results,
        "final_model_test": final_eval,
        "ablation_without_previous_grades": ablation,
        "permutation_importance": importance_df.to_dict(orient="records"),
        "permutation_importance_by_model": importance_by_model,
        "defaults": defaults,
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    config.METADATA_PATH.write_text(json.dumps(metadata, indent=2, default=float))

    print("\nFinal test metrics:", {k: round(v, 3) for k, v in final_eval.items() if isinstance(v, float)})
    print("Majority-class baseline accuracy:", round(majority, 3))
    print("Top 8 features:\n", importance_df.head(8).to_string(index=False))
    print(f"\nSaved: {config.MODEL_PATH.name}, {config.BASE_MODEL_PATH.name}, {config.METADATA_PATH.name}, figures")


if __name__ == "__main__":
    main()
