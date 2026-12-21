"""Evaluate primary pipelines. Run with python -m src.evaluate."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from .preprocessing import build_preprocessor, split_data
from .train import ROOT, SEED, candidates


def metrics(y, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), f1=f1_score(y, pred), auc=roc_auc_score(y, prob),
                tn=tn, fp=fp, fn=fn, tp=tp)


def compare(X, y, models):
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    rows, curves = [], {}
    for name, model in models.items():
        pred = np.empty(len(y), dtype=int)
        prob = np.empty(len(y))
        train, valid = [], []
        for a, b in folds:
            pipe = make_pipeline(build_preprocessor(X.iloc[a]), clone(model))
            pipe.fit(X.iloc[a], y.iloc[a])
            train.append(pipe.score(X.iloc[a], y.iloc[a]))
            pred[b] = pipe.predict(X.iloc[b])
            prob[b] = pipe.predict_proba(X.iloc[b])[:, 1]
            valid.append(accuracy_score(y.iloc[b], pred[b]))
        rows.append(dict(model=name, train_mean=np.mean(train), cv_mean=np.mean(valid),
                         **metrics(y, pred, prob)))
        curves[name] = roc_curve(y, prob)[:2]
    return pd.DataFrame(rows).set_index("model"), curves


def plot(scores, curves, folder):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    for (name, row), ax in zip(scores.iterrows(), axes.flat):
        counts = row[['tn', 'fp', 'fn', 'tp']].to_numpy(dtype=int).reshape(2, 2)
        ConfusionMatrixDisplay(counts).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
    roc = axes[-1, -1]
    for name, (x, y) in curves.items():
        roc.plot(x, y, label=f"{name} ({scores.loc[name, 'auc']:.3f})")
    roc.plot([0, 1], [0, 1], ':', color='gray')
    roc.set(title="Development ROC", xlabel="False positive rate", ylabel="True positive rate")
    roc.legend(fontsize=8)
    fig.suptitle("Out-of-fold development predictions (587) and final holdout (147)")
    fig.savefig(folder / "evaluation.png", dpi=150)
    plt.close(fig)


def run():
    folder = ROOT / "reports"
    folder.mkdir(exist_ok=True)
    raw = ROOT / "data" / "raw"
    X, val, y, labels, _ = split_data(pd.read_csv(raw / "train.csv"), pd.read_csv(raw / "test.csv"))
    models = candidates()
    comparison, curves = compare(X, y, models)
    winner = comparison.cv_mean.idxmax()
    final = make_pipeline(build_preprocessor(X), models[winner]).fit(X, y)
    result = metrics(labels, final.predict(val), final.predict_proba(val)[:, 1])
    scores = pd.concat([comparison, pd.DataFrame([result], index=[f"Holdout · {winner}"])])
    scores.index.name = "model"
    scores.to_csv(folder / "evaluation.csv", float_format="%.8f")
    for name in ("Logistic regression", "Random forest"):
        pipe = final if name == winner else make_pipeline(build_preprocessor(X), models[name]).fit(X, y)
        values = pipe[-1].coef_[0] if name == "Logistic regression" else pipe[-1].feature_importances_
        if name == "Logistic regression":
            effects = pd.DataFrame(index=pipe[0].get_feature_names_out())
        effects[name] = values
    effects.to_csv(folder / "feature_effects.csv", index_label="feature")
    plot(scores, curves, folder)
    print(scores.round(4).to_string())


if __name__ == "__main__":
    run()
