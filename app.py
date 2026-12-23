import random
from pathlib import Path
from urllib.parse import quote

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

st.set_page_config(page_title="Pulsar Star Prediction", page_icon="🌌", layout="wide")


# ---------- Space theme ----------
def svg_url(body, w, h):
    svg = f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}'>{body}</svg>"
    return f'url("data:image/svg+xml,{quote(svg)}")'


def stars(count, size, radius, seed):
    rnd = random.Random(seed)
    dots = "".join(
        f"<circle cx='{rnd.randrange(size)}' cy='{rnd.randrange(size)}' r='{radius * rnd.uniform(.5, 1.3):.1f}' "
        f"fill='{rnd.choice(['#fff', '#fff', '#bcd4ff', '#ffe3b0'])}' opacity='{rnd.uniform(.4, 1):.2f}'/>"
        for _ in range(count)
    )
    return svg_url(dots, size, size)


def constellation(points):
    line = " ".join(f"{x},{y}" for x, y in points)
    dots = "".join(f"<circle cx='{x}' cy='{y}' r='3.5' fill='#fff'/>" for x, y in points)
    return svg_url(f"<polyline points='{line}' fill='none' stroke='#8fb8ff' stroke-width='1' opacity='.6'/>{dots}", 260, 180)


ROCKET = svg_url(
    "<path d='M30 4C45 18 46 45 40 66H20C14 45 15 18 30 4Z' fill='#e8edff'/>"
    "<circle cx='30' cy='30' r='7' fill='#4cc9f0' stroke='#6d5bd0' stroke-width='3'/>"
    "<path d='M20 48 6 74l16-8ZM40 48l14 26-16-8Z' fill='#ff5d8f'/>"
    "<path d='M22 68q8 34 16 0Z' fill='#ffb703'/>", 60, 100)

SAUCER = svg_url(
    "<path d='M30 30a20 20 0 0 1 40 0Z' fill='#4cc9f0' opacity='.85'/>"
    "<ellipse cx='50' cy='36' rx='47' ry='13' fill='#9d8df1'/>"
    "<g fill='#ffe66d'><circle cx='24' cy='37' r='3'/><circle cx='50' cy='41' r='3'/><circle cx='76' cy='37' r='3'/></g>", 100, 55)

DIPPER = constellation([(12, 40), (55, 55), (95, 72), (135, 100), (145, 145), (225, 150), (240, 95), (135, 100)])
CASSIOPEIA = constellation([(15, 50), (70, 120), (128, 80), (180, 140), (245, 45)])

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800&family=Exo+2:wght@400;600&display=swap');

.stApp {
  background:
    radial-gradient(ellipse 60% 45% at 85% 12%, rgba(157,78,221,.38), transparent 70%),
    radial-gradient(ellipse 55% 50% at 10% 85%, rgba(0,150,199,.28), transparent 70%),
    radial-gradient(ellipse 70% 18% at 55% 55%, rgba(255,93,143,.13), transparent 70%),
    #060818;
  color: #e8edff;
  font-family: 'Exo 2', sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: rgba(12,15,40,.92); border-right: 1px solid #343a78; }
h1, h2, h3 { font-family: 'Orbitron', sans-serif !important; }
h1 { text-shadow: 0 0 18px #7b5cff, 0 0 42px #4cc9f0; }
h3 { color: #9fdcff !important; font-size: 1.25rem !important; }

[data-testid="stForm"] {
  background: rgba(16,20,52,.72); border: 1px solid #4a50a0; border-radius: 22px;
  box-shadow: 0 0 40px rgba(123,92,255,.28);
}
[data-testid="stNumberInput"] input, [data-testid="stNumberInput"] button {
  background: #141a40 !important; color: #fff !important;
}
[data-testid="stWidgetLabel"] p, [data-testid="stSidebar"] *, button[role="tab"] p { color: #dce3ff; }
button[role="tab"][aria-selected="true"] p { color: #4cc9f0; }
[data-testid="stFormSubmitButton"] button {
  background: linear-gradient(90deg, #7b2ff7, #f72585); color: #fff; border: 0;
  border-radius: 999px; padding: .6rem 2.4rem; box-shadow: 0 0 22px rgba(247,37,133,.55);
}
[data-testid="stFormSubmitButton"] button:hover { filter: brightness(1.2); color: #fff; }

.sky, .ship { position: fixed; pointer-events: none; background-repeat: no-repeat; background-size: contain; }
.sky.stars { inset: 0; background-repeat: repeat; background-size: auto; animation: twinkle 5s ease-in-out infinite alternate; }
.far { background-image: __FAR__; }
.near { background-image: __NEAR__; animation-delay: -2.5s !important; }
.dipper { width: 260px; height: 180px; top: 70px; right: 2%; background-image: __DIPPER__; opacity: .7; }
.cass { width: 220px; height: 150px; bottom: 3%; left: 22%; background-image: __CASS__; opacity: .5; }
.rocket { width: 54px; height: 90px; left: -80px; bottom: 8%; background-image: __ROCKET__; animation: launch 28s linear infinite; }
.saucer { width: 100px; height: 55px; right: 4%; top: 36%; background-image: __SAUCER__; animation: hover 7s ease-in-out infinite; }

@keyframes twinkle { from { opacity: .45; } to { opacity: 1; } }
@keyframes launch {
  from { transform: translate(0, 0) rotate(60deg); }
  to { transform: translate(115vw, -66vw) rotate(60deg); }
}
@keyframes hover { 50% { transform: translate(-24px, 22px) rotate(-6deg); } }
@media (max-width: 900px) { .dipper, .cass, .saucer { display: none; } }
@media (prefers-reduced-motion: reduce) { .sky, .ship { animation: none !important; } .rocket { display: none; } }
</style>
<div class="sky stars far"></div><div class="sky stars near"></div>
<div class="sky dipper"></div><div class="sky cass"></div>
<div class="ship rocket"></div><div class="ship saucer"></div>
"""
for key, value in {
    "__FAR__": stars(140, 500, .8, 1), "__NEAR__": stars(35, 700, 1.6, 2),
    "__DIPPER__": DIPPER, "__CASS__": CASSIOPEIA, "__ROCKET__": ROCKET, "__SAUCER__": SAUCER,
}.items():
    CSS = CSS.replace(key, value)
st.markdown(CSS, unsafe_allow_html=True)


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


st.title("🌌 Pulsar Star Prediction")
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
        submitted = st.form_submit_button("🚀 Predict", type="primary")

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
