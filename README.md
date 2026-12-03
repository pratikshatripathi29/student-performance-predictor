# 🎓 AI-Based Student Performance Predictor

A complete, end-to-end machine-learning project: data → preprocessing → EDA → feature engineering →
model comparison → evaluation → Streamlit web app → deployment.

The app classifies each student as **🔴 At Risk**, **🟠 Needs Improvement** or **🟢 Performing Well**,
shows which factors matter, supports single and batch (CSV) prediction, and gives personalised suggestions.

## Quick start

```bash
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\Activate.ps1      | macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
python -m src.eda        # optional: regenerate EDA figures
python -m src.train      # optional: retrain; a trained model is already included
streamlit run app.py
```

Full beginner walkthrough (D drive, VS Code, Git, deployment): **[docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md)**.

## Dataset

[UCI Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance) (Cortez & Silva, 2008),
Mathematics course file `student-mat.csv`: 395 students, 33 columns, two Portuguese secondary schools.
Licence: CC BY 4.0. Column dictionary: [docs/DATASET.md](docs/DATASET.md).

**Target definition (no leakage).** The final grade `G3` (0-20) is converted to a label using the Portuguese pass
mark, decided before modelling: `<10` At Risk · `10-13` Needs Improvement · `>=14` Performing Well.
`G3` is never used as a feature.

**Mapping to the brief.** The dataset has no direct "attendance %" or "assignment score". We use
`absences` (attendance), `G1`/`G2` (previous marks), `studytime` (study hours in 4 bands).

## Results (real output of `python -m src.train`)

Stratified 80/20 split (316 train / 79 test); hyper-parameters tuned with 5-fold CV on the training set only.

| Model | CV macro-F1 | Test accuracy | Test macro-F1 | ROC-AUC (OvR) |
|---|---|---|---|---|
| Logistic Regression | 0.852 | 0.886 | 0.891 | 0.967 |
| Decision Tree | **0.877** | 0.899 | 0.905 | 0.961 |
| Random Forest | 0.860 | 0.899 | 0.907 | 0.964 |

* **Selected model:** Decision Tree (best cross-validated macro-F1), then sigmoid-calibrated
  (calibration lowered log-loss 0.336 → 0.329). Final test accuracy **91.1%**, macro-F1 **0.916**.
* Majority-class baseline accuracy: **41.8%**.
* With only 79 test students, 1 student ≈ 1.3 percentage points; the three models are statistically indistinguishable.

### ⚠️ Honest limitations

* The model depends overwhelmingly on the **2nd-period grade (G2)**, then G1. Without G1/G2 the same model reaches only
  **44.3%** accuracy (baseline 41.8%). It is useful *after* two grading periods, not as an early-warning tool based on
  background data alone.
* Small dataset (395 students, 2 schools, one country). Do not assume it generalises elsewhere.
* The what-if analysis shows model associations, not causal effects.
* Predictions should support, never replace, a teacher's judgement.

## Project structure

```
student-performance-predictor/
├── app.py                  # Streamlit app (6 pages)
├── requirements.txt
├── data/raw/student-mat.csv
├── src/
│   ├── config.py           # paths, thresholds, feature lists, form spec
│   ├── data.py             # load, clean, label, outlier report
│   ├── features.py         # feature engineering + sklearn Pipeline
│   ├── train.py            # tuning, evaluation, calibration, saving
│   ├── eda.py              # EDA figures
│   ├── predict.py          # loading model, single & batch prediction, validation
│   └── recommend.py        # rule-based advice + what-if analysis
├── models/                 # model.joblib, base_pipeline.joblib, metadata.json
├── reports/figures/        # EDA and evaluation plots
├── tests/test_pipeline.py  # pytest suite
└── docs/                   # SETUP_GUIDE, DATASET, INTERVIEW_PREP
```

## How leakage is avoided

1. `G3` (used only to build the label) is excluded from the features.
2. The train/test split happens before any statistic is learned.
3. Imputation, scaling and encoding live **inside** the scikit-learn `Pipeline`, so they are fitted on training data only
   (and inside each CV fold).
4. Model choice uses CV scores, not the test set.
5. Engineered features use only the student's own row.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Deployment

Streamlit Community Cloud, main file `app.py`. Steps and troubleshooting in [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md).

## Credits

Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T (CC BY 4.0).
