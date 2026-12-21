"""Run from the project root with python -m src.train."""
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline

from .preprocessing import build_preprocessor, split_data

SEED = 42
ROOT = Path(__file__).resolve().parents[1]


def candidates():
    return {
        "Majority": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Random forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
        "MLP": MLPClassifier(hidden_layer_sizes=(32, 16), early_stopping=True,
                             max_iter=500, random_state=SEED),
    }


def benchmark(X, y):
    """Compare preprocessing choices on identical development folds."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(cv.split(X, y))
    rows = []
    for name, model in candidates().items():
        for keep in (False, True):
            pipeline = make_pipeline(build_preprocessor(X, keep_cholesterol=keep), model)
            scores = cross_val_score(pipeline, X, y, cv=folds, scoring="accuracy",
                                     error_score="raise")
            rows.append({
                "model": name,
                "cholesterol_zero": "retain" if keep else "impute",
                "mean_accuracy": scores.mean(),
                "fold_sd": scores.std(ddof=1),
                **{f"fold_{i}": score for i, score in enumerate(scores, 1)},
            })
    return pd.DataFrame(rows)


def run():
    raw = ROOT / "data" / "raw"
    X, _, y, _, _ = split_data(pd.read_csv(raw / "train.csv"), pd.read_csv(raw / "test.csv"))
    return benchmark(X, y)


if __name__ == "__main__":
    results = run()
    folder = ROOT / "reports"
    folder.mkdir(exist_ok=True)
    results.to_csv(folder / "development_cv.csv", index=False, float_format="%.8f")
    print(results.iloc[:, :4].to_string(index=False))
