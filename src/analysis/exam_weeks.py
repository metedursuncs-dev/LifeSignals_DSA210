"""Does my listening change around exams?

The main question is all exam days (midterms and finals) against regular class
days. Midterms and finals are also shown on their own.

Run from the project folder: python src/analysis/exam_weeks.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INPUT_FILE = Path("data/processed/daily_features.csv")
EXAMS_FILE = Path("data/exam_dates.csv")
RESULT_FILE = Path("reports/exam_week_tests.csv")
FIGURE_FILE = Path("reports/figures/exam_weeks.png")
COUNTDOWN_FILE = Path("reports/figures/midterm_countdown.png")

FEATURES = {
    "music_minutes": "Music per day (min)",
    "night_minutes": "Music 00:00-05:00 (min)",
    "short_play_share": "Plays under 30 s (share)",
    "repeat_share_first20": "Repeats in first 20 songs (share)",
}
COMPARISONS = {
    "all exams": ["midterms", "finals"],
    "midterms": ["midterms"],
    "finals": ["finals"],
}
SHUFFLES = 10_000


def holm(p_values):
    """Holm correction, because four features are tested at once."""
    order = p_values.sort_values().index
    adjusted = {}
    largest = 0
    for i, name in enumerate(order):
        value = min(1, p_values[name] * (len(order) - i))
        largest = max(largest, value)
        adjusted[name] = largest
    return pd.Series(adjusted)


def difference(values, is_exam):
    return np.nanmean(values[is_exam]) - np.nanmean(values[~is_exam])


def pick_days(daily, exam_phases):
    """Class days and the chosen exam days, only from terms that have both."""
    days = daily[daily["phase"].isin(["classes"] + exam_phases)].copy()
    days["is_exam"] = days["phase"] != "classes"
    has_exams = days.groupby("term")["is_exam"].transform("any")
    return days[has_exams]


def run_tests(days, rng):
    """Days next to each other are similar, so a normal test that treats every
    day as independent is too optimistic. Instead, move the exam days to a
    random place in each term and see how often the change is as big."""
    rows = {}
    for feature in FEATURES:
        normal = []
        exam = []
        moved = []
        for _, one_term in days.groupby("term", sort=False):
            values = one_term[feature].to_numpy()
            is_exam = one_term["is_exam"].to_numpy()
            normal.append(np.nanmean(values[~is_exam]))
            exam.append(np.nanmean(values[is_exam]))
            every_place = [difference(values, np.roll(is_exam, i)) for i in range(len(values))]
            moved.append(rng.choice(every_place, SHUFFLES))

        changes = np.array(exam) - np.array(normal)
        random_changes = np.mean(moved, axis=0)
        as_big = np.sum(np.abs(random_changes) >= abs(changes.mean()))
        rows[feature] = {
            "terms": len(changes),
            "exam_days": days["is_exam"].sum(),
            "classes_mean": np.mean(normal),
            "exam_mean": np.mean(exam),
            "terms_higher_in_exams": np.sum(changes > 0),
            "p": (as_big + 1) / (SHUFFLES + 1),
        }
    results = pd.DataFrame(rows).T
    results["p_holm"] = holm(results["p"])
    return results


def plot_terms(days):
    means = days.groupby(["term", "is_exam"], sort=False)[list(FEATURES)].mean()
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, (feature, label) in zip(axes, FEATURES.items()):
        for term in days["term"].unique():
            values = [means.loc[(term, False), feature], means.loc[(term, True), feature]]
            color = "firebrick" if values[1] > values[0] else "steelblue"
            ax.plot([0, 1], values, marker="o", color=color)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["class days", "exam days"])
        ax.set_xlim(-0.3, 1.3)
        ax.set_ylim(bottom=0)
        ax.set_title(label, fontsize=11)
    fig.suptitle("Each line is one term (red: higher around exams, blue: lower)")
    fig.tight_layout()
    fig.savefig(FIGURE_FILE, dpi=150)


def check_music_before_midterms(daily, rng):
    """Is the change still there after removing two other explanations?"""
    days = pick_days(daily, ["midterms"])

    # 1. Midterms are often on Saturdays, and I listen less at weekends.
    by_weekday = days.copy()
    by_weekday["weekday"] = by_weekday["day"].dt.dayofweek
    class_days = by_weekday[~by_weekday["is_exam"]]
    usual = class_days.groupby(["term", "weekday"])["music_minutes"].mean().rename("usual")
    by_weekday = by_weekday.join(usual, on=["term", "weekday"])
    by_weekday["music_minutes"] -= by_weekday["usual"]

    # 2. Midterms are not at the start of a term, so slow changes could matter.
    by_month = days.copy()
    around = daily["music_minutes"].rolling(29, center=True, min_periods=10).mean()
    by_month["music_minutes"] -= around[by_month.index]

    print("\nMusic before midterms, compared with")
    for name, changed in [("the same weekday", by_weekday), ("the 4 weeks around it", by_month)]:
        row = run_tests(changed, rng).loc["music_minutes"]
        print(f"{name}: {row['exam_mean'] - row['classes_mean']:+.0f} min, p = {row['p']:.3f}")


def plot_countdown(daily, exams):
    """Music on the days before the next midterm."""
    days = pick_days(daily, ["midterms"])
    midterms = exams.loc[exams["exam"] == "midterm", ["date"]].sort_values("date")
    days = pd.merge_asof(days, midterms, left_on="day", right_on="date", direction="forward")
    days["days_left"] = (days["date"] - days["day"]).dt.days
    # Terms have different levels, so compare each day with its own term.
    term_mean = days.groupby("term")["music_minutes"].transform("mean")
    days["change"] = days["music_minutes"] - term_mean
    bars = days[days["days_left"] <= 10].groupby("days_left")["change"].agg(["mean", "size"])
    print("\nMinutes above or below the term average, by days left to the next midterm")
    print(bars.round(0).astype(int).T.to_string())

    fig, ax = plt.subplots(figsize=(9, 4))
    colors = ["firebrick" if left <= 3 else "steelblue" for left in bars.index]
    ax.bar(bars.index, bars["mean"], color=colors)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.invert_xaxis()
    ax.set_xticks(bars.index)
    ax.set_xticklabels(["exam" if left == 0 else left for left in bars.index])
    ax.set_xlabel("Days left to the next midterm (red: counted as exam days)")
    ax.set_ylabel("Minutes vs. term average")
    ax.set_title("Music per day in the run-up to a midterm")
    fig.tight_layout()
    fig.savefig(COUNTDOWN_FILE, dpi=150)


if __name__ == "__main__":
    daily = pd.read_csv(INPUT_FILE, parse_dates=["day"])
    exams = pd.read_csv(EXAMS_FILE, parse_dates=["date"])
    rng = np.random.default_rng(0)

    all_results = []
    for name, exam_phases in COMPARISONS.items():
        results = run_tests(pick_days(daily, exam_phases), rng)
        results.insert(0, "comparison", name)
        all_results.append(results)
    all_results = pd.concat(all_results)
    all_results.round(4).to_csv(RESULT_FILE, index_label="feature")
    plot_terms(pick_days(daily, COMPARISONS["all exams"]))
    print(all_results.round(3).to_string())
    check_music_before_midterms(daily, rng)
    plot_countdown(daily, exams)
