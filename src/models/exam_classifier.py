"""Can a model tell exam days (midterms and finals) from regular class days?

Run from the project folder: python src/models/exam_classifier.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

INPUT_FILE = Path("data/processed/daily_features.csv")
RESULT_FILE = Path("reports/classifier_scores.csv")
FEATURES = ["music_minutes", "night_minutes", "podcast_minutes", "songs",
            "short_play_share", "repeat_share"]
SHUFFLES = 500


def compare_with_last_month(daily):
    """My habits change over the years, so use the difference from the
    previous 28 days. Only past days are used."""
    values = daily[FEATURES]
    usual = values.shift(1).rolling(28, min_periods=7).mean()
    # A missing value means "nothing unusual known", which is 0.
    return (values - usual).fillna(0)


def make_models():
    return {
        "logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced")),
        "random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced",
            random_state=0, n_jobs=4),
    }


def test_on_unseen_terms(model, X, y, terms):
    """Trains on all terms except one and tests on that one."""
    scores = []
    for term in terms.unique():
        test = terms == term
        model.fit(X[~test], y[~test])
        chance = model.predict_proba(X[test])[:, 1]
        scores.append({
            "term": term,
            "auc": roc_auc_score(y[test], chance),
            "balanced_accuracy": balanced_accuracy_score(y[test], chance > 0.5),
        })
    return pd.DataFrame(scores)


def shift_labels(y, terms, rng):
    """Moves the exam days to a random place in their own term, keeping the
    gaps between them."""
    moved = y.copy()
    for term in terms.unique():
        rows = terms == term
        moved[rows] = np.roll(y[rows].to_numpy(), rng.integers(1, rows.sum()))
    return moved


if __name__ == "__main__":
    daily = pd.read_csv(INPUT_FILE, parse_dates=["day"])
    features = compare_with_last_month(daily)

    use = daily["phase"].isin(["classes", "midterms", "finals"])
    X = features[use]
    y = (daily.loc[use, "phase"] != "classes").astype(int)
    terms = daily.loc[use, "term"]
    print(f"{len(y)} days, {y.sum()} of them exam days")

    all_scores = []
    for name, model in make_models().items():
        scores = test_on_unseen_terms(model, X, y, terms)
        scores.insert(0, "model", name)
        all_scores.append(scores)
        print(f"\n{name}")
        print(scores.drop(columns="model").round(2).to_string(index=False))
        print(f"mean AUC {scores['auc'].mean():.2f}, "
              f"mean balanced accuracy {scores['balanced_accuracy'].mean():.2f}")
    pd.concat(all_scores).round(3).to_csv(RESULT_FILE, index=False)

    # How good does the model look when the exam dates are wrong?
    rng = np.random.default_rng(0)
    model = make_models()["logistic regression"]
    real = all_scores[0]["auc"].mean()
    fake = []
    for _ in range(SHUFFLES):
        fake.append(test_on_unseen_terms(model, X, shift_labels(y, terms, rng), terms)["auc"].mean())
    p_value = (np.sum(np.array(fake) >= real) + 1) / (SHUFFLES + 1)
    print(f"\nlogistic regression AUC {real:.2f}, wrong dates {np.mean(fake):.2f}, p = {p_value:.3f}")

    model.fit(X, y)
    weights = pd.Series(model[-1].coef_[0], index=FEATURES)
    print("\nLogistic regression weights (positive: more likely an exam day)")
    print(weights.sort_values(key=abs, ascending=False).round(2).to_string())
