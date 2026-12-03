# Interview preparation (answers grounded in THIS project's real results)

## 30-second pitch
"I built an end-to-end ML app that classifies secondary-school students as At Risk, Needs Improvement or Performing Well
using the UCI Student Performance dataset (395 students). I compared Logistic Regression, Decision Tree and Random Forest
inside scikit-learn Pipelines, tuned with 5-fold CV, calibrated the probabilities, and deployed a six-page Streamlit app
with single and batch prediction. The final model scores 91% accuracy / 0.92 macro-F1 on a held-out test set, but I also
showed that it depends mostly on the previous grade, and that without it accuracy falls to 44%."

## Architecture
CSV → `data.py` (clean, label from G3) → stratified split → `Pipeline[ add_features → ColumnTransformer(impute+scale | impute+one-hot) → classifier ]`
→ GridSearchCV (macro-F1) → select by CV → CalibratedClassifierCV → `joblib` → Streamlit loads the same object → predictions.

## Project and design questions
1. **How did you define the classes without leakage?** From G3 with the Portuguese pass mark (10) and 14 as a "good" cut-off, decided before modelling. G3 is excluded from the features.
2. **Why is G2 so dominant, and is that a problem?** G2 is the previous period's grade; it correlates 0.90 with G3. It is legitimate information at prediction time but makes the task easy. I ran an ablation without G1/G2: 44.3% accuracy vs 41.8% baseline. So the model is a "mid-year" tool, not an early-warning tool.
3. **Where is data leakage possible and how did you prevent it?** Target in features, fitting scalers/imputers on all data, selecting models on the test set. Fixed with a pre-split, in-pipeline preprocessing, CV-based selection.
4. **Why stratified split?** Keeps class proportions equal in train and test (important with 395 rows).
5. **Why macro-F1 for tuning?** Treats all three classes equally; accuracy hides weak classes.
6. **Why a Pipeline?** Same transformations in training, CV and the app; prevents leakage and train/serve skew.
7. **Why did you select the Decision Tree if Random Forest has a similar score?** Best CV macro-F1 (0.877 vs 0.860). On 79 test samples the models are indistinguishable (1 student = 1.3 pp); I say so openly and chose by CV, not by test.
8. **What did you do about probabilities?** Sigmoid (Platt) calibration with 5-fold CV; kept because log-loss fell 0.336 → 0.329. Decision-tree probabilities are otherwise coarse.
9. **What are the limitations?** Small data, two schools, one country, self-reported features, G2 dominance, correlation ≠ causation.
10. **How would you improve it?** More data/schools, early-term features only, per-class thresholds, SHAP explanations, monitoring drift, fairness audit by sex/school.
11. **Ethical concerns?** Labelling students can stigmatise; model should assist teachers; check bias across groups; never use as sole decision basis; protect personal data.

## Algorithms
**Logistic regression** - linear model; softmax over classes gives probabilities. Hyper-parameter `C` = inverse regularisation (smaller = stronger). Pros: fast, interpretable, well calibrated. Cons: linear boundaries, needs scaling.
**Decision tree** - recursive if/else splits chosen by impurity reduction (Gini). Key params: `max_depth`, `min_samples_leaf`. Pros: interpretable, no scaling needed. Cons: overfits, unstable. (Best: depth 3, leaf 3.)
**Random forest** - many trees on bootstrap samples with random feature subsets; votes averaged. Key params: `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features`. Pros: robust, strong default. Cons: less interpretable, slower.
**Bias-variance:** shallow tree = high bias / low variance; deep tree = low bias / high variance; forests reduce variance by averaging.

## Preprocessing
* Median imputation (robust to outliers), most-frequent for categories.
* StandardScaler: needed for logistic regression (regularisation and optimisation are scale-sensitive); harmless for trees.
* One-hot encoding for nominal categories (`handle_unknown="ignore"` so unseen categories do not crash the app).
* Outliers: IQR rule found a few extreme absences; kept (real data), scaling + tree models are tolerant.

## Metrics
* **Accuracy** = correct / total; misleading with imbalance or when a baseline is already high (here 41.8% by always guessing one class).
* **Precision** = TP/(TP+FP); **Recall** = TP/(TP+FN); **F1** = harmonic mean. **Macro** averages across classes equally.
* **Confusion matrix** (final model, test): At Risk 25/1/0, Needs Improvement 4/29/0, Performing Well 0/2/18 → errors are between *adjacent* classes only.
* **ROC-AUC (one-vs-rest)** = probability a random positive ranks above a random negative; ~0.96 for all models.
* **Log-loss / Brier** measure probability quality (calibration).
* For this use case **recall on At Risk** matters most (missing an at-risk student is the costly error): 0.96 on the test set.

## Feature importance
Permutation importance: shuffle one column on the test set and record the drop in macro-F1. Model-agnostic and works on original columns. Top features: G2 (≈0.47-0.57), then G1. Caveat: correlated features share importance.

## Streamlit and deployment
* Streamlit reruns the script on every interaction; `st.cache_resource` loads the model once, `st.cache_data` caches the dataset, `st.session_state` keeps the last prediction between pages.
* Joblib stores the fitted Pipeline; the app calls `predict_proba` on it so preprocessing is identical.
* Deployment: GitHub repo → Streamlit Cloud builds from `requirements.txt`; the model files are committed. If scikit-learn versions differ, the app retrains automatically.
* Input validation: slider/number ranges in the UI; CSV schema, range and category checks for batch uploads.
