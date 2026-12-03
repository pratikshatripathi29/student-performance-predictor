"""
AI-Based Student Performance Predictor - Streamlit application.

Run locally:   streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import config
from src.data import load_dataset, outlier_report
from src.predict import (REQUIRED_BATCH_COLUMNS, load_artifacts, predict_frame,
                         predict_one, template_csv, validate_batch)
from src.recommend import rule_based, what_if

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")

COLORS = {"At Risk": "#D64545", "Needs Improvement": "#E6A117", "Performing Well": "#2E9E5B"}
ICONS = {"At Risk": "🔴", "Needs Improvement": "🟠", "Performing Well": "🟢"}

st.markdown("""
<style>
.badge {display:inline-block;padding:.45rem 1rem;border-radius:999px;color:white;
        font-weight:700;font-size:1.15rem;}
.card  {border:1px solid rgba(128,128,128,.3);border-radius:12px;padding:1rem 1.2rem;margin-bottom:.6rem;}
.small {font-size:.85rem;opacity:.8;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ cached resources
@st.cache_resource(show_spinner="Loading model (first run may retrain, ~1 minute)...")
def get_model():
    return load_artifacts()


@st.cache_data(show_spinner=False)
def get_data():
    X, y, df = load_dataset()
    df = df.copy()
    df["Category"] = [config.CLASS_NAMES[i] for i in y]
    return df


model, meta = get_model()
data = get_data()
defaults = meta["defaults"]


def badge(cls: str) -> str:
    return f'<span class="badge" style="background:{COLORS[cls]}">{ICONS[cls]} {cls}</span>'


# ------------------------------------------------------------------ student input form
def student_form():
    """Draw the input form; returns (submitted, profile dict)."""
    with st.form("student_form"):
        st.subheader("Key academic factors")
        cols = st.columns(3)
        profile = {}
        for i, name in enumerate(config.KEY_INPUTS):
            with cols[i % 3]:
                profile[name] = widget(name)
        with st.expander("More details (optional - typical values are pre-filled)"):
            others = [n for n in config.FEATURE_SPEC if n not in config.KEY_INPUTS]
            cols = st.columns(3)
            for i, name in enumerate(others):
                with cols[i % 3]:
                    profile[name] = widget(name)
        submitted = st.form_submit_button("🔮 Predict performance", type="primary", width="stretch")
    return submitted, profile


def widget(name):
    label, kind, opts, default, help_ = config.FEATURE_SPEC[name]
    help_ = help_ or None
    if kind == "cat":
        return st.selectbox(label, opts, index=opts.index(default), help=help_, key=f"in_{name}")
    lo, hi = opts
    if hi - lo <= 5:
        return st.slider(label, lo, hi, default, help=help_, key=f"in_{name}")
    return int(st.number_input(label, lo, hi, default, step=1, help=help_, key=f"in_{name}"))


# ------------------------------------------------------------------ pages
def page_home():
    st.title("🎓 AI-Based Student Performance Predictor")
    st.write("A machine-learning application that classifies students into **At Risk**, "
             "**Needs Improvement** or **Performing Well**, shows which factors matter, and "
             "suggests personalised ways to improve.")
    t = meta["final_model_test"]
    c = st.columns(4)
    c[0].metric("Students in dataset", meta["n_students"])
    c[1].metric("Selected model", meta["selected_model"])
    c[2].metric("Test accuracy", f"{t['accuracy']:.1%}")
    c[3].metric("Test macro-F1", f"{t['f1_macro']:.3f}")
    st.caption(f"Metrics come from {meta['n_test']} held-out students the model never saw during training.")

    st.subheader("How the categories are defined")
    th = meta["thresholds"]
    st.markdown(f"""
The dataset contains each student's final grade **G3** (0-20). The label is derived from it using the
Portuguese pass mark, *before* any modelling:

| Category | Final grade G3 |
|---|---|
| 🔴 At Risk | below {th['at_risk_below']} |
| 🟠 Needs Improvement | {th['at_risk_below']} to {th['performing_well_from'] - 1} |
| 🟢 Performing Well | {th['performing_well_from']} or above |

**G3 itself is never given to the model** (that would be data leakage). The model only sees earlier
information: previous period grades (G1, G2), absences, study time, failures and background factors.
""")
    st.subheader("How to use this app")
    st.markdown("""
1. **Student Prediction** - enter one student's details and get a prediction with probabilities.
2. **Dashboard** - explore patterns in the training data.
3. **Batch Prediction** - upload a CSV with many students.
4. **Model Insights** - model comparison, evaluation metrics and feature importance.
5. **Recommendations** - personalised improvement suggestions for the last predicted student.
""")
    st.info("**Data mapping note:** the public UCI dataset has no direct *attendance %* or *assignment score* "
            "columns. This project uses **absences** as the attendance indicator, **G1/G2** as previous marks and "
            "**studytime** (4 bands) as study hours. Source: Cortez & Silva (2008), UCI Machine Learning "
            "Repository, CC BY 4.0.")


def page_predict():
    st.title("🔮 Student Prediction")
    st.write("Fill in the student's details and press **Predict**. Defaults are typical values from the dataset.")
    submitted, profile = student_form()
    if submitted:
        try:
            idx, proba = predict_one(model, profile, defaults)
        except Exception as e:  # defensive: never show a raw traceback to the user
            st.error(f"Prediction failed: {e}")
            return
        st.session_state["profile"] = profile
        st.session_state["result"] = (idx, proba)

    if "result" not in st.session_state:
        return
    idx, proba = st.session_state["result"]
    profile = st.session_state["profile"]
    cls = config.CLASS_NAMES[idx]

    st.divider()
    left, right = st.columns([1, 1.3])
    with left:
        st.markdown("#### Predicted category")
        st.markdown(badge(cls), unsafe_allow_html=True)
        st.write("")
        st.metric("Model confidence", f"{proba.max():.0%}")
        if proba.max() < 0.55:
            st.warning("Low confidence: this student sits near a category boundary. Treat the result as a hint, not a verdict.")
        label = "calibrated" if meta["calibrated"] else "raw model"
        st.caption(f"Probabilities are {label} estimates from the {meta['selected_model']}.")
    with right:
        fig = go.Figure(go.Bar(x=proba * 100, y=config.CLASS_NAMES, orientation="h",
                               marker_color=[COLORS[c] for c in config.CLASS_NAMES],
                               text=[f"{p:.0%}" for p in proba], textposition="auto"))
        fig.update_layout(height=250, margin=dict(l=0, r=0, t=30, b=0), title="Class probabilities",
                          xaxis=dict(range=[0, 100], title="%"))
        st.plotly_chart(fig, width="stretch")

    st.markdown("#### Why this prediction?")
    imp = pd.DataFrame(meta["permutation_importance"]).head(3)
    top = ", ".join(f"**{f}**" for f in imp["feature"])
    st.write(f"For the {meta['selected_model']}, the factors that most influence predictions overall are {top}. "
             "Here is how this student compares with the typical student in the dataset:")
    rows = []
    for k in ["G1", "G2", "absences", "studytime", "failures"]:
        typical = float(data[k].median())
        v = profile[k]
        rows.append({"Factor": config.FEATURE_SPEC[k][0], "This student": v, "Typical (median)": typical,
                     "Status": "above typical" if v > typical else ("below typical" if v < typical else "typical")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("For absences and failures, *higher* is worse; for grades and study time, *higher* is better.")
    st.success("Open the **Recommendations** page for a personalised improvement plan.")


def page_dashboard():
    st.title("📊 Dashboard")
    st.write("Patterns in the historical data (395 students, Mathematics course).")
    f1, f2, f3 = st.columns(3)
    schools = f1.multiselect("School", sorted(data["school"].unique()), default=sorted(data["school"].unique()))
    sexes = f2.multiselect("Sex", sorted(data["sex"].unique()), default=sorted(data["sex"].unique()))
    cats = f3.multiselect("Category", config.CLASS_NAMES, default=config.CLASS_NAMES)
    d = data[data["school"].isin(schools) & data["sex"].isin(sexes) & data["Category"].isin(cats)]
    if d.empty:
        st.warning("No students match the current filters.")
        return

    c = st.columns(4)
    c[0].metric("Students", len(d))
    c[1].metric("Average final grade", f"{d['G3'].mean():.1f} / 20")
    c[2].metric("At Risk share", f"{(d['Category'] == 'At Risk').mean():.0%}")
    c[3].metric("Average absences", f"{d['absences'].mean():.1f}")

    a, b = st.columns(2)
    with a:
        counts = d["Category"].value_counts().reindex(config.CLASS_NAMES).fillna(0).reset_index()
        counts.columns = ["Category", "Students"]
        st.plotly_chart(px.bar(counts, x="Category", y="Students", color="Category", color_discrete_map=COLORS,
                               title="Students per category"), width="stretch")
    with b:
        st.plotly_chart(px.histogram(d, x="G3", nbins=21, color="Category", color_discrete_map=COLORS,
                                     title="Distribution of final grades (G3)"), width="stretch")
    a, b = st.columns(2)
    with a:
        st.plotly_chart(px.scatter(d, x="absences", y="G3", color="Category", color_discrete_map=COLORS,
                                   opacity=.7, title="Attendance proxy: absences vs final grade"),
                        width="stretch")
    with b:
        st.plotly_chart(px.box(d, x="studytime", y="G3", color="Category", color_discrete_map=COLORS,
                               title="Final grade by weekly study time (1 = <2h ... 4 = >10h)"),
                        width="stretch")
    a, b = st.columns(2)
    with a:
        st.plotly_chart(px.scatter(d, x="G2", y="G3", color="Category", color_discrete_map=COLORS,
                                   opacity=.7, title="Previous (G2) vs final (G3) grade"), width="stretch")
    with b:
        num = config.NUMERIC_FEATURES + ["G3"]
        corr = d[num].corr(numeric_only=True)
        st.plotly_chart(px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                  title="Correlation heatmap", aspect="auto"), width="stretch")
    with st.expander("What do these charts show?"):
        st.markdown("""
- **Category bar / histogram:** the classes are reasonably balanced; the grade distribution has a spike at 0 (students who did not take the final exam).
- **Absences vs G3:** the relationship is weak and noisy; absences alone do not predict the final grade well in this data.
- **Study time box plot:** median grades rise only slightly with study time - self-reported study bands are a coarse measure.
- **G2 vs G3 and heatmap:** the previous grades (G1, G2) are by far the strongest correlates of the final grade.
- Correlation is **not** causation.
""")
    with st.expander("Outlier check (1.5 x IQR rule)"):
        st.dataframe(outlier_report(d), hide_index=True, width="stretch")


def page_batch():
    st.title("📁 Batch Prediction")
    st.write(f"Upload a CSV with one student per row. Required columns: **{', '.join(REQUIRED_BATCH_COLUMNS)}**. "
             "Any other column from the dataset is optional; missing ones are filled with typical training values.")
    st.download_button("⬇️ Download example CSV template", template_csv(defaults), "student_template.csv", "text/csv")
    up = st.file_uploader("Upload CSV", type=["csv"])
    if up is None:
        return
    try:
        df = pd.read_csv(up)
    except Exception as e:
        st.error(f"Could not read the file as CSV: {e}")
        return
    if df.empty:
        st.error("The file has no rows.")
        return
    if len(df) > 5000:
        st.error("Please upload at most 5,000 rows at a time.")
        return
    errors, warns, bad = validate_batch(df)
    for e in errors:
        st.error(e)
    if errors:
        return
    for w in warns:
        st.warning(w)
    ok = df[~bad]
    if ok.empty:
        st.error("No valid rows to predict.")
        return
    res = predict_frame(model, ok, defaults)
    out = pd.concat([ok, res], axis=1)
    st.success(f"Predicted {len(out)} students.")
    counts = res["Predicted category"].value_counts().reindex(config.CLASS_NAMES).fillna(0).reset_index()
    counts.columns = ["Category", "Students"]
    a, b = st.columns([1, 2])
    with a:
        st.dataframe(counts, hide_index=True, width="stretch")
    with b:
        st.plotly_chart(px.pie(counts, names="Category", values="Students", color="Category",
                               color_discrete_map=COLORS, hole=.45), width="stretch")
    show = out.copy()
    for col in [c for c in show.columns if c.startswith("P(")] + ["Confidence"]:
        show[col] = show[col].round(3)
    st.dataframe(show, width="stretch")
    st.download_button("⬇️ Download predictions (CSV)", show.to_csv(index=False), "predictions.csv", "text/csv")


def page_insights():
    st.title("🧠 Model Insights")
    res = meta["results"]
    table = pd.DataFrame({
        n: {"CV macro-F1 (train)": r["cv_f1_macro"], "Accuracy": r["test"]["accuracy"],
            "Precision (macro)": r["test"]["precision_macro"], "Recall (macro)": r["test"]["recall_macro"],
            "F1 (macro)": r["test"]["f1_macro"], "ROC-AUC (OvR)": r["test"]["roc_auc_ovr"]}
        for n, r in res.items()}).T
    st.subheader("1. Model comparison")
    st.dataframe(table.style.format("{:.3f}").highlight_max(axis=0, color="#cfe8d5"), width="stretch")
    st.caption(f"Test set = {meta['n_test']} students, so one student is ~{1 / meta['n_test']:.1%} accuracy. "
               "Differences of 1-2 students between models are within noise. "
               f"**{meta['selected_model']}** was selected because it had the best cross-validated macro-F1 on the training data "
               "(the test set was not used to choose).")
    st.plotly_chart(px.bar(table.drop(columns="CV macro-F1 (train)").reset_index().melt("index"),
                           x="index", y="value", color="variable", barmode="group",
                           labels={"index": "Model", "value": "Score", "variable": "Metric"}),
                    width="stretch")
    with st.expander("Best hyper-parameters found by grid search"):
        st.json({n: r["best_params"] for n, r in res.items()})

    st.subheader("2. Confusion matrix and per-class results")
    name = st.selectbox("Model", list(res), index=list(res).index(meta["selected_model"]))
    cm = np.array(res[name]["test"]["confusion_matrix"])
    st.plotly_chart(px.imshow(cm, text_auto=True, x=config.CLASS_NAMES, y=config.CLASS_NAMES,
                              color_continuous_scale="Blues", labels=dict(x="Predicted", y="Actual")),
                    width="stretch")
    pc = pd.DataFrame({"Class": config.CLASS_NAMES, "Recall": res[name]["test"]["per_class_recall"],
                       "F1": res[name]["test"]["per_class_f1"]})
    st.dataframe(pc.style.format({"Recall": "{:.2f}", "F1": "{:.2f}"}), hide_index=True)
    st.caption("Recall for *At Risk* answers: of all genuinely at-risk students, how many did we catch? "
               "Missing an at-risk student is the most costly error.")
    if (config.FIGURES_DIR / "roc_curves.png").exists():
        with st.expander("ROC curves (one-vs-rest)"):
            st.image(str(config.FIGURES_DIR / "roc_curves.png"))

    st.subheader("3. Feature importance")
    imp_name = st.selectbox("Model for importance", list(res), index=list(res).index(meta["selected_model"]), key="imp")
    imp = pd.DataFrame(meta["permutation_importance_by_model"][imp_name]).head(12).iloc[::-1]
    st.plotly_chart(px.bar(imp, x="importance", y="feature", error_x="std", orientation="h",
                           labels={"importance": "Drop in macro-F1 when shuffled"}), width="stretch")
    st.caption("Permutation importance: shuffle one column on the test set and measure how much the score drops. "
               "A feature with ~0 importance is not used (or is redundant with another one).")

    st.subheader("4. Important honesty checks")
    abl = meta["ablation_without_previous_grades"]
    cal_text = ("calibrated with sigmoid (Platt) scaling using 5-fold cross-validation, kept because it lowered log-loss"
                if meta["calibrated"] else "left uncalibrated because calibration did not improve log-loss")
    st.markdown(f"""
- **Accuracy alone can mislead.** Always compare against a baseline: always predicting the most common class gives
  **{meta['majority_class_baseline_accuracy']:.1%}** accuracy here. We therefore also report macro precision/recall/F1,
  per-class recall, the confusion matrix and ROC-AUC.
- **The model leans heavily on previous grades.** Without G1/G2 (and derived features) the same model reaches only
  **{abl['accuracy']:.1%}** accuracy (macro-F1 {abl['f1_macro']:.2f}), barely above the baseline. So the high scores mostly
  reflect that the 2nd-period grade strongly predicts the final grade. The model is best used *after* at least two
  grading periods, not as an early-warning system from background data alone.
- **Probabilities:** {cal_text} (test log-loss {meta['final_model_test']['log_loss']:.3f}, Brier {meta['final_model_test']['brier']:.3f}).
- **Small data:** 395 students from two schools in Portugal. Results may not transfer to other schools or countries.
- Predictions support teachers; they should never be the sole basis for decisions about a student.
""")


def page_recommend():
    st.title("💡 Recommendations")
    if "profile" not in st.session_state:
        st.info("No student yet. Go to **Student Prediction**, enter details and press *Predict*; the personalised plan appears here.")
        return
    profile = st.session_state["profile"]
    idx, proba = st.session_state["result"]
    cls = config.CLASS_NAMES[idx]
    st.markdown(f"Latest student: {badge(cls)}", unsafe_allow_html=True)
    st.write("")

    st.subheader("Action plan")
    tips = rule_based(profile, idx)
    if not tips:
        st.write("No specific concerns detected.")
    pcol = {"High": "#D64545", "Medium": "#E6A117", "Low": "#2E9E5B"}
    for t in tips:
        st.markdown(f'<div class="card"><b style="color:{pcol[t["priority"]]}">{t["priority"]} priority</b> · '
                    f'<b>{t["area"]}</b><br>{t["advice"]}</div>', unsafe_allow_html=True)

    st.subheader("What-if analysis")
    st.write("We re-score the same student after improving one factor at a time:")
    sc = what_if(model, profile, defaults)
    if sc:
        df = pd.DataFrame(sc)
        fmt = {c: "{:.0%}" for c in df.columns if c.startswith("P(")}
        st.dataframe(df.style.format(fmt), hide_index=True, width="stretch")
        st.caption("These are **model associations, not guaranteed outcomes**. In this dataset the model relies mostly on "
                   "previous grades, so changes in study time or absences may show little effect even though they matter in practice.")
    else:
        st.write("No applicable scenarios for this student.")


PAGES = {
    "🏠 Home": page_home,
    "🔮 Student Prediction": page_predict,
    "📊 Dashboard": page_dashboard,
    "📁 Batch Prediction": page_batch,
    "🧠 Model Insights": page_insights,
    "💡 Recommendations": page_recommend,
}

with st.sidebar:
    st.title("🎓 Navigation")
    choice = st.radio("Go to", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption(f"Model: {meta['selected_model']}\n\nTrained on {meta['n_train']} students, tested on {meta['n_test']}.")
PAGES[choice]()
