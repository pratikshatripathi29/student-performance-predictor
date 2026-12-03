"""
Personalised suggestions.

Two complementary parts:
1. RULES   - transparent if/then advice based on the student's own values.
2. WHAT-IF - re-run the trained model with one factor improved and show how the
             predicted probabilities move. These are model *associations*, not
             guaranteed causal effects, and the app says so.
"""
from __future__ import annotations

from . import config
from .predict import predict_one


def rule_based(profile: dict, class_idx: int) -> list[dict]:
    """Return a list of {priority, area, advice} sorted High -> Low."""
    p = profile
    tips = []

    def add(priority, area, advice):
        tips.append({"priority": priority, "area": area, "advice": advice})

    g1, g2 = p.get("G1", 10), p.get("G2", 10)
    avg = (g1 + g2) / 2
    if g2 < 10:
        add("High", "Current marks",
            f"The 2nd-period grade ({g2}/20) is below the pass mark of 10. Arrange extra help in the "
            "weakest topics now and review past tests with a teacher to find recurring mistakes.")
    elif g2 < 14:
        add("Medium", "Current marks",
            f"The 2nd-period grade ({g2}/20) passes but leaves room to grow. Aim for +2 marks by doing "
            "weekly practice problems and correcting every error.")
    if g2 < g1:
        add("High", "Declining trend",
            f"Marks fell from {g1} to {g2}. Identify what changed (new topics, motivation, schedule) "
            "and speak to the teacher before the next assessment.")
    elif g2 > g1:
        add("Low", "Positive trend", f"Marks improved from {g1} to {g2}. Keep the current routine going.")

    if p.get("absences", 0) >= 10:
        add("High", "Attendance",
            f"{p['absences']} absences is high for this dataset (typical student: ~4). Missed lessons "
            "accumulate; agree an attendance plan and catch up on missed material.")
    elif p.get("absences", 0) >= 5:
        add("Medium", "Attendance", "Absences are above the typical level. Try to attend every lesson this term.")

    if p.get("studytime", 2) <= 1:
        add("High", "Study habits",
            "Less than 2 hours of study per week. Build a fixed schedule of 30-45 minute sessions, "
            "increasing gradually toward 5+ hours per week.")
    elif p.get("studytime", 2) == 2:
        add("Medium", "Study habits", "2-5 hours per week. A modest increase with active recall "
            "(self-testing) can help.")

    if p.get("failures", 0) >= 1:
        add("High", "Previous failures",
            "Earlier class failures often leave knowledge gaps. Revisit the foundations with a tutor "
            "or remedial sessions.")

    if p.get("higher") == "no":
        add("Medium", "Motivation",
            "A conversation with a counsellor about goals and options may help reconnect effort with outcomes.")

    if p.get("Dalc", 1) >= 3 or p.get("Walc", 1) >= 4:
        add("Medium", "Lifestyle", "High reported alcohol use is associated with lower results; "
            "consider talking to a counsellor or trusted adult.")
    if p.get("goout", 3) >= 4 and p.get("studytime", 2) <= 2:
        add("Low", "Time balance", "Frequent outings plus low study time: block fixed study slots "
            "before social plans.")
    if p.get("health", 3) <= 2:
        add("Medium", "Wellbeing", "Poor health can hurt concentration. Seek support if it persists.")
    if class_idx == 0 and p.get("schoolsup") == "no":
        add("High", "Support", "Ask about school support programmes or paid tutoring; students flagged "
            "At Risk benefit most from early, structured help.")
    if class_idx == 2 and not tips:
        add("Low", "Keep going", "Performance is strong. Consider stretch goals, peer tutoring or advanced tasks.")

    order = {"High": 0, "Medium": 1, "Low": 2}
    return sorted(tips, key=lambda t: order[t["priority"]])


def what_if(model, profile: dict, defaults: dict) -> list[dict]:
    """Re-score the student after improving one factor at a time."""
    _, base = predict_one(model, profile, defaults)
    scenarios = []

    def run(name, changes):
        new = {**profile, **changes}
        if all(profile.get(k) == v for k, v in changes.items()):
            return
        _, pr = predict_one(model, new, defaults)
        scenarios.append({
            "Scenario": name,
            "P(At Risk) now": base[0], "P(At Risk) after": pr[0],
            "P(Performing Well) now": base[2], "P(Performing Well) after": pr[2],
        })

    run("2nd-period grade +2", {"G2": min(20, profile.get("G2", 10) + 2)})
    run("2nd-period grade +4", {"G2": min(20, profile.get("G2", 10) + 4)})
    run("Absences halved", {"absences": int(profile.get("absences", 0) // 2)})
    run("Study time one level higher", {"studytime": min(4, int(profile.get("studytime", 2)) + 1)})
    return scenarios
