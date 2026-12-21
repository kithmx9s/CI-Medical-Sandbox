"""Local teaching demo for the Dataquest competition."""
import pandas as pd
import streamlit as st

from src.preprocessing import TARGET
from src.submission import fit_final
from src.train import ROOT

st.set_page_config(page_title="Heart disease • Model lab", layout="wide")


@st.cache_resource
def load_model(version):
    frame = pd.read_csv(ROOT / "data/raw/train.csv")
    labels = frame.pop(TARGET)
    if frame.shape != (734, 11) or set(labels) != {0, 1}:
        raise ValueError("Expected the original 734 labelled rows and 11 features.")
    model = fit_final(frame, labels)
    return model, model[0].transform(frame).mean(axis=0)


st.caption("CI MEDICAL SANDBOX   /   DATAQUEST")
st.title("Heart disease model lab")
st.info("Use fictional examples only. This educational model cannot diagnose disease or guide care.")
demo, results = st.tabs(["Explore a case", "Model performance"])

with results:
    st.subheader("Logistic regression · accuracy")
    for item, (label, score) in zip(st.columns(4), [
        ("Development · 5 folds", "84.84%"), ("Holdout · 147 rows", "78.91%"),
        ("Kaggle public", "92.39%"), ("Kaggle private", "84.78%"),
    ]):
        item.metric(label, score)
    st.write("The holdout had 15 missed positives and 16 false positives. The final model "
             "used all 734 labelled rows. Kaggle scored the submission after the deadline.")
    st.caption("Different evaluation samples can produce different scores. No external clinical validation.")
    st.image(str(ROOT / "reports/evaluation.png"))

with demo:
    path = ROOT / "data/raw/train.csv"
    if not path.exists():
        st.warning("Place heart_train.csv at data/raw/train.csv, then refresh.")
        st.stop()
    try:
        model, center = load_model(path.stat().st_mtime_ns)
    except (ValueError, KeyError) as exc:
        st.error(f"Check the training CSV. {exc}")
        st.stop()

    inputs, output = st.columns([3, 2], gap="large")
    with inputs:
        st.subheader("Fictional case")
        st.caption("Change any field to recalculate the score.")
        a, b = st.columns(2)
        case = dict(
            Age=a.number_input("Age (years)", 29, 77, 55),
            Sex=b.selectbox("Sex as recorded", ["F", "M"]),
            RestingBP=a.number_input("Resting BP (mmHg)", 80, 200, 130),
            Cholesterol=b.number_input("Cholesterol (mg/dL)", 50, 610, 220),
            MaxHR=a.number_input("Maximum heart rate (bpm)", 60, 205, 145),
            Oldpeak=b.number_input("ST depression (Oldpeak)", -3.0, 6.5, 1.0, 0.1),
            FastingBS=a.selectbox("Fasting glucose above 120 mg/dL", [0, 1],
                                   format_func=lambda x: ["No", "Yes"][x]),
            ExerciseAngina=b.selectbox("Exercise-induced angina", ["N", "Y"],
                                        format_func={"N": "No", "Y": "Yes"}.get),
            RestingECG=a.selectbox("Resting ECG", ["Normal", "ST", "LVH"]),
            ST_Slope=b.selectbox("ST slope", ["Flat", "Up", "Down"]),
        )
        pain = {"ATA": "Atypical angina", "TA": "Typical angina",
                "NAP": "Non-anginal pain", "ASY": "Asymptomatic"}
        case["ChestPainType"] = st.selectbox("Chest pain type", list(pain), format_func=pain.get)

    row = pd.DataFrame([case])[model.feature_names_in_]
    probability = float(model.predict_proba(row)[0, 1])
    with output.container(border=True):
        st.caption("LOGISTIC REGRESSION   /   CLASS 1")
        st.metric("Model probability", f"{probability:.2%}")
        st.progress(probability)
        label = int(model.predict(row)[0])
        st.write(f"**Predicted class {label}** · {'Positive' if label else 'Negative'}")
        st.caption("Decision threshold 50%. This score has not been calibrated for personal risk.")
        st.divider()
        st.subheader("What moves the score?")
        terms = (model[0].transform(row)[0] - center) * model[-1].coef_[0]
        names = sorted(case, key=len, reverse=True)
        effects = dict.fromkeys(names, 0.0)
        for key, effect in zip(model[0].get_feature_names_out(), terms):
            field = key.split("__", 1)[1]
            name = next(n for n in names if field == n or field.startswith(n + "_"))
            effects[name] += effect
        for name in sorted(names, key=lambda n: abs(effects[n]), reverse=True)[:4]:
            st.write(f"{name}  **{effects[name]:+.2f}**")
        st.caption("Largest shifts in log odds from the training average. Positive values "
                   "raise the score. These associations do not establish cause.")
