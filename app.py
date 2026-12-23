from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "pulsar_model.joblib"

# Raw inputs: column name -> (label, default value)
# Defaults are a typical non-pulsar (class medians from the notebook)
INPUTS = {
    "ip_mean": ("Mean", 117.26),
    "ip_std": ("Standard deviation", 47.49),
    "ip_kurtosis": ("Excess kurtosis", 0.19),
    "ip_skewness": ("Skewness", 0.12),
    "dm_mean": ("Mean", 2.64),
    "dm_std": ("Standard deviation", 17.62),
    "dm_kurtosis": ("Excess kurtosis", 8.76),
    "dm_skewness": ("Skewness", 90.67),
}
FEATURES = list(INPUTS)

st.set_page_config(page_title="Pulsar Star Prediction", page_icon="✨", layout="wide")


@st.cache_resource
def load_model():
    saved = joblib.load(MODEL_PATH)
    return saved["model"], saved["scaler"]


def validate(df):
    """Return an error message, or None if the data can be used."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        return f"Missing columns: {', '.join(missing)}"
    values = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        return "All feature values must be numbers, with no blanks."
    if (values["ip_std"] <= 0).any():
        return "ip_std must be greater than 0."
    if (values[["dm_mean", "dm_std"]] < 0).any().any():
        return "dm_mean and dm_std cannot be negative."
    return None


def predict(df, model, scaler):
    """Apply the same feature engineering and scaling as the notebook."""
    X = df[FEATURES].astype(float).copy()
    X["ip_mean_std_ratio"] = X["ip_mean"] / X["ip_std"]
    X["dm_mean"] = np.log1p(X["dm_mean"])
    X["dm_std"] = np.log1p(X["dm_std"])
    X_scaled = pd.DataFrame(scaler.transform(X), columns=X.columns)
    return model.predict(X_scaled), model.predict_proba(X_scaled)[:, 1]


st.title("✨ Pulsar Star Prediction")
st.write("Check whether a radio signal candidate is a pulsar, using eight signal statistics.")

if not MODEL_PATH.exists():
    st.error("pulsar_model.joblib not found. Put it in the same folder as app.py.")
    st.stop()

try:
    model, scaler = load_model()
except Exception as e:
    st.error(
        "The model could not be loaded. Make sure the library versions in "
        f"requirements.txt match the ones used to train it.\n\nDetails: {e}"
    )
    st.stop()

single_tab, batch_tab = st.tabs(["Single prediction", "Batch prediction (CSV)"])

with single_tab:
    with st.form("single"):
        values = {}
        left, right = st.columns(2)
        groups = [(left, "Integrated pulse profile", "ip_"), (right, "DM-SNR curve", "dm_")]
        for column, heading, prefix in groups:
            with column:
                st.subheader(heading)
                for name, (label, default) in INPUTS.items():
                    if name.startswith(prefix):
                        values[name] = st.number_input(label, value=default, format="%.4f", key=name)
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        row = pd.DataFrame([values])
        error = validate(row)
        if error:
            st.error(error)
        else:
            label, proba = predict(row, model, scaler)
            if label[0] == 1:
                st.success("Pulsar detected. Send this candidate for manual verification.")
            else:
                st.info("Not a pulsar (likely interference or noise).")
            st.metric("Pulsar score", f"{proba[0]:.1%}")
            st.progress(float(proba[0]))
            st.caption("The model was trained on SMOTE-balanced data, so this score is not a true probability.")

with batch_tab:
    st.write("Upload a CSV with a header row containing these columns:")
    st.code(",".join(FEATURES))
    uploaded = st.file_uploader("CSV file", type="csv")
    if uploaded:
        try:
            data = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            st.stop()
        error = "The file has no rows." if data.empty else validate(data)
        if error:
            st.error(error)
        else:
            labels, probas = predict(data, model, scaler)
            result = data.copy()
            result["prediction"] = np.where(labels == 1, "Pulsar", "Non-Pulsar")
            result["pulsar_score"] = probas.round(4)
            st.write(f"Found **{int(labels.sum())}** pulsar(s) in {len(result)} candidate(s).")
            st.dataframe(result)
            st.download_button(
                "Download results", result.to_csv(index=False), "predictions.csv", "text/csv"
            )

with st.sidebar:
    st.header("About the model")
    st.write("Tuned Random Forest trained on the HTRU2 dataset.")
    st.table(pd.DataFrame(
        {"Test score": ["0.971", "0.801", "0.909", "0.851", "0.975"]},
        index=["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
    ))
