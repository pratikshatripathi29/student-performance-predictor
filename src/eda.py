"""
Exploratory data analysis: saves Matplotlib/Seaborn figures to reports/figures.
Run from the project root:   python -m src.eda
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from . import config
from .data import load_dataset, load_raw, outlier_report


def main():
    sns.set_theme(style="whitegrid")
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    _, y, df = load_dataset()
    df["Category"] = [config.CLASS_NAMES[i] for i in y]
    palette = {"At Risk": "#D64545", "Needs Improvement": "#E6A117", "Performing Well": "#2E9E5B"}

    print("Shape:", raw.shape, "| duplicates:", int(raw.duplicated().sum()))
    miss = raw.isna().sum()
    print("Missing values:\n", miss[miss > 0].to_string() or "none")
    print("\nOutliers (IQR rule):\n", outlier_report(df).head(6).to_string(index=False))
    print("\nMean final grade by category:\n", df.groupby("Category")["G3"].mean().round(2).to_string())
    print("\nCorrelation with G3:\n", df[config.NUMERIC_FEATURES + ["G3"]].corr()["G3"].drop("G3")
          .sort_values(key=abs, ascending=False).round(2).head(8).to_string())

    # 1 histogram of final grade
    plt.figure(figsize=(8, 4.5))
    sns.histplot(df, x="G3", bins=21, hue="Category", palette=palette, multiple="stack")
    plt.title("Distribution of final grade (G3)")
    plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "eda_grade_hist.png", dpi=130); plt.close()

    # 2 bar chart of classes
    plt.figure(figsize=(6, 4))
    order = config.CLASS_NAMES
    sns.countplot(data=df, x="Category", order=order, palette=palette, hue="Category", legend=False)
    plt.title("Students per performance category")
    plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "eda_class_balance.png", dpi=130); plt.close()

    # 3 box plots: study time and absences by category
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.boxplot(data=df, x="studytime", y="G3", ax=ax[0], color="#9ecae1")
    ax[0].set_title("Final grade by study time band")
    sns.boxplot(data=df, x="Category", y="absences", order=order, palette=palette, hue="Category", legend=False, ax=ax[1])
    ax[1].set_title("Absences by category (outliers shown as dots)")
    plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "eda_boxplots.png", dpi=130); plt.close()

    # 4 attendance (absences) vs marks
    plt.figure(figsize=(7, 4.5))
    sns.scatterplot(data=df, x="absences", y="G3", hue="Category", palette=palette, alpha=.7)
    plt.title("Absences vs final grade")
    plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "eda_absences_vs_grade.png", dpi=130); plt.close()

    # 5 correlation heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[config.NUMERIC_FEATURES + ["G3"]].corr(), cmap="RdBu_r", center=0, annot=True, fmt=".1f",
                annot_kws={"size": 7})
    plt.title("Correlation heatmap (numeric columns)")
    plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "eda_correlation.png", dpi=130); plt.close()
    print("\nSaved EDA figures to", config.FIGURES_DIR)


if __name__ == "__main__":
    main()
