"""Task 02 utilities. Keep the raw holdout separate until final evaluation."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "HeartDisease"


def split_data(train, test):
    """Return development and validation X/y plus aligned competition features."""
    y = train[TARGET]
    if y.isna().any() or set(y.unique()) != {0, 1}:
        raise ValueError("Expected binary HeartDisease labels (0 and 1)")
    X = train.drop(columns=TARGET)
    frames = []
    for frame in (X, test):
        ids = [c for c in frame if c.lower() == "id"]
        features = frame.drop(columns=ids)
        if features.shape[1] != 11 or not features.columns.is_unique:
            raise ValueError("Expected 11 distinct features after excluding id")
        frames.append(features)
    X, external = frames
    if set(X) != set(external):
        raise ValueError("Train and test feature names differ")
    split = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    return (*split, external[X.columns])


def feature_groups(X):
    """Treat coded groups, including fasting blood sugar, as categorical."""
    coded = {"sex", "chestpaintype", "fastingbs", "restingecg", "exerciseangina", "stslope"}
    categorical = [
        c for c in X
        if c.lower().replace("_", "") in coded or not pd.api.types.is_numeric_dtype(X[c])
    ]
    return [c for c in X if c not in categorical], categorical


def mask_zero_measurements(frame, *, keep_cholesterol=False):
    """Assume zeros in these two measurements represent missing readings."""
    out = frame.copy()
    for column in ("Cholesterol", "RestingBP"):
        if column in out and not (keep_cholesterol and column == "Cholesterol"):
            out[column] = out[column].mask(out[column].eq(0))
    return out


def build_preprocessor(X, *, keep_cholesterol=False):
    """Pass this unfitted transformer to the model pipeline for each CV run."""
    numeric, categorical = feature_groups(X)
    return ColumnTransformer([
        ("num", make_pipeline(
            FunctionTransformer(
                mask_zero_measurements, feature_names_out="one-to-one",
                kw_args={"keep_cholesterol": keep_cholesterol},
            ),
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
        ), numeric),
        ("cat", make_pipeline(
            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), categorical),
    ])
