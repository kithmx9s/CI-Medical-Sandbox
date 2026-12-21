"""Generate the competition file locally without contacting Kaggle."""
import pandas as pd
from sklearn.pipeline import make_pipeline

from .preprocessing import TARGET, build_preprocessor
from .train import ROOT, candidates


def assemble(sample, predictions):
    if list(sample) != ["id", "target"] or sample.id.tolist() != list(range(184)):
        raise ValueError("Expected the original id,target template with IDs 0 through 183")
    if len(predictions) != len(sample) or not pd.Series(predictions).isin([0, 1]).all():
        raise ValueError("Expected 184 binary predictions")
    return sample.assign(target=list(predictions)).astype({"target": int})


def fit_final(train, y):
    model = make_pipeline(build_preprocessor(train), candidates()["Logistic regression"])
    model.fit(train, y)
    return model


def run():
    raw = ROOT / "data" / "raw"
    train = pd.read_csv(raw / "train.csv")
    test = pd.read_csv(raw / "test.csv")
    sample = pd.read_csv(raw / "sample_submission.csv")
    y = train.pop(TARGET)
    if train.shape != (734, 11) or set(y) != {0, 1}:
        raise ValueError("Unexpected training data")
    if test.shape != (184, 11) or set(test) != set(train):
        raise ValueError("Unexpected competition features")
    model = fit_final(train, y)
    # The test file has no ID column. Preserve its original row order.
    result = assemble(sample, model.predict(test[train.columns]))
    path = ROOT / "submissions" / "submission.csv"
    path.parent.mkdir(exist_ok=True)
    result.to_csv(path, index=False)
    pd.testing.assert_frame_equal(pd.read_csv(path), result, check_dtype=False)
    print(path, result.target.value_counts().to_dict())


if __name__ == "__main__":
    run()
