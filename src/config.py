"""
Central configuration for the whole project.

Keeping paths, column names and thresholds in ONE file means that the training
script, the tests and the Streamlit app can never disagree with each other.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "raw" / "student-mat.csv"
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"
MODEL_PATH = MODELS_DIR / "model.joblib"               # model used for predictions
BASE_MODEL_PATH = MODELS_DIR / "base_pipeline.joblib"  # uncalibrated, for interpretation
METADATA_PATH = MODELS_DIR / "metadata.json"

# ---------------------------------------------------------------- target
RANDOM_STATE = 42
TARGET_SOURCE = "G3"  # final-period grade (0-20). It is ONLY used to build the label.
CLASS_NAMES = ["At Risk", "Needs Improvement", "Performing Well"]
# G3 < 10  -> At Risk            (10 is the pass mark in the Portuguese system)
# 10..13   -> Needs Improvement
# G3 >= 14 -> Performing Well
RISK_THRESHOLD = 10
WELL_THRESHOLD = 14

# ---------------------------------------------------------------- features
NUMERIC_FEATURES = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
    "freetime", "goout", "Dalc", "Walc", "health", "absences", "G1", "G2",
]
CATEGORICAL_FEATURES = [
    "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason",
    "guardian", "schoolsup", "famsup", "paid", "activities", "nursery",
    "higher", "internet", "romantic",
]
RAW_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns created by src/features.py (feature engineering)
ENGINEERED_NUMERIC = ["grade_avg", "grade_trend", "parent_edu", "alcohol_avg", "social_index"]

# ---------------------------------------------------------------- UI specification
# name: (label, kind, options_or_range, default, help text)
# kind "int" -> options is (min, max); kind "cat" -> options is a list of values
FEATURE_SPEC = {
    "G1": ("1st period grade (0-20)", "int", (0, 20), 10, "Marks in the first term exam/report."),
    "G2": ("2nd period grade (0-20)", "int", (0, 20), 10, "Marks in the second term exam/report."),
    "absences": ("Number of absences", "int", (0, 93), 4, "Used as the attendance indicator (fewer absences = better attendance)."),
    "studytime": ("Weekly study time (1-4)", "int", (1, 4), 2, "1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h per week."),
    "failures": ("Past class failures", "int", (0, 3), 0, "Number of earlier class failures (3 means 3 or more)."),
    "higher": ("Wants higher education?", "cat", ["yes", "no"], "yes", ""),
    "age": ("Age", "int", (15, 22), 17, ""),
    "sex": ("Sex", "cat", ["F", "M"], "F", ""),
    "school": ("School", "cat", ["GP", "MS"], "GP", "GP = Gabriel Pereira, MS = Mousinho da Silveira"),
    "address": ("Home address type", "cat", ["U", "R"], "U", "U = urban, R = rural"),
    "famsize": ("Family size", "cat", ["GT3", "LE3"], "GT3", "GT3 = more than 3, LE3 = 3 or fewer"),
    "Pstatus": ("Parents live", "cat", ["T", "A"], "T", "T = together, A = apart"),
    "Medu": ("Mother's education (0-4)", "int", (0, 4), 2, "0 none ... 4 higher education"),
    "Fedu": ("Father's education (0-4)", "int", (0, 4), 2, "0 none ... 4 higher education"),
    "Mjob": ("Mother's job", "cat", ["at_home", "health", "other", "services", "teacher"], "other", ""),
    "Fjob": ("Father's job", "cat", ["at_home", "health", "other", "services", "teacher"], "other", ""),
    "reason": ("Reason for choosing school", "cat", ["course", "home", "other", "reputation"], "course", ""),
    "guardian": ("Guardian", "cat", ["mother", "father", "other"], "mother", ""),
    "traveltime": ("Travel time to school (1-4)", "int", (1, 4), 1, "1: <15 min ... 4: >1 hour"),
    "schoolsup": ("Extra school support?", "cat", ["no", "yes"], "no", ""),
    "famsup": ("Family educational support?", "cat", ["yes", "no"], "yes", ""),
    "paid": ("Paid extra classes?", "cat", ["no", "yes"], "no", ""),
    "activities": ("Extra-curricular activities?", "cat", ["no", "yes"], "no", ""),
    "nursery": ("Attended nursery school?", "cat", ["yes", "no"], "yes", ""),
    "internet": ("Internet at home?", "cat", ["yes", "no"], "yes", ""),
    "romantic": ("In a romantic relationship?", "cat", ["no", "yes"], "no", ""),
    "famrel": ("Family relationship quality (1-5)", "int", (1, 5), 4, "1 very bad ... 5 excellent"),
    "freetime": ("Free time after school (1-5)", "int", (1, 5), 3, ""),
    "goout": ("Going out with friends (1-5)", "int", (1, 5), 3, ""),
    "Dalc": ("Workday alcohol use (1-5)", "int", (1, 5), 1, "1 very low ... 5 very high"),
    "Walc": ("Weekend alcohol use (1-5)", "int", (1, 5), 1, "1 very low ... 5 very high"),
    "health": ("Health status (1-5)", "int", (1, 5), 3, "1 very bad ... 5 very good"),
}
KEY_INPUTS = ["G1", "G2", "absences", "studytime", "failures", "higher"]
