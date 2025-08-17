import json
import numpy as np
import pandas as pd
import streamlit as st
from joblib import load

st.set_page_config(page_title="Vehicle Price Predictor", layout="centered")
import sys, pandas as pd, numpy as np
from datetime import datetime
CURRENT_YEAR = datetime.now().year

def _to_numeric_series(s):
    return pd.to_numeric(
        s.astype(str).str.replace(r"[^0-9\.\-]", "", regex=True),
        errors="coerce"
    )

def add_age_and_clean(df):
    df = df.copy()
    for col in ["name", "description"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()
    for col in ["year", "mileage", "cylinders", "doors"]:
        if col in df.columns:
            df[col] = _to_numeric_series(df[col])
    if "year" in df.columns:
        df["age"] = CURRENT_YEAR - df["year"]
    return df

# register under __main__ so joblib pickle can resolve it
sys.modules["__main__"].add_age_and_clean = add_age_and_clean
# ---------- Load artifacts ----------
@st.cache_resource
def load_artifacts(model_path="model.joblib", metrics_path="metrics.json"):
    model = load(model_path)  # pipeline with cleaning + preprocessing + ridge
    metrics = {}
    try:
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
    except Exception:
        pass
    return model, metrics

pipe, metrics = load_artifacts()

def ensure_all_columns(df: pd.DataFrame, model) -> pd.DataFrame:
    """
    Make sure every column expected by the ColumnTransformer exists.
    Also ensure 'year' exists so the cleaning step can compute 'age'.
    """
    # Which columns the preprocessor expects:
    prep = model.named_steps["prep"]
    expected = []
    for name, trans, cols in prep.transformers:
        if isinstance(cols, list):
            expected.extend(cols)
        elif isinstance(cols, str):
            expected.append(cols)

    # Add any missing columns with safe defaults
    for col in expected:
        if col not in df.columns:
            if col in ["name", "description"]:
                df[col] = ""
            elif col in ["mileage", "cylinders", "doors", "age"]:
                df[col] = np.nan
            else:
                df[col] = None

    if "year" not in df.columns:
        df["year"] = np.nan  # cleaning step will compute 'age' if year present

    return df

def predict_price(df_input: pd.DataFrame) -> np.ndarray:
    df_ready = ensure_all_columns(df_input.copy(), pipe)
    preds_log = pipe.predict(df_ready)
    preds = np.expm1(preds_log)
    return preds

def fmt_money(x):
    try:
        return f"${float(x):,.2f}"
    except Exception:
        return str(x)

st.title("🚗 Vehicle Price Predictor")
st.caption("Internship baseline • Ridge + OneHot + TF-IDF (USD)")

# Show metrics if available
colA, colB, colC = st.columns(3)
if metrics.get("model"):
    colA.metric("MAE (test)", f"{metrics['model']['MAE']:,.0f} USD")
    colB.metric("RMSE (test)", f"{metrics['model']['RMSE']:,.0f} USD")
    colC.metric("R² (test)", f"{metrics['model']['R2']:.3f}")
else:
    st.info("Train the model first to see metrics (metrics.json).")

tab1, tab2 = st.tabs(["Single prediction", "Batch CSV"])

# ---------- TAB 1: Single ----------
with tab1:
    st.subheader("Enter vehicle details")
    with st.form("single_form", clear_on_submit=False):
        name = st.text_input("name", value="2024 Jeep Wagoneer Series II")
        description = st.text_area("description", value="", height=120)
        c1, c2, c3 = st.columns(3)
        make = c1.text_input("make", value="Jeep")
        model_name = c2.text_input("model", value="Wagoneer")
        year = c3.number_input("year", value=2024, step=1)

        c4, c5, c6 = st.columns(3)
        mileage = c4.number_input("mileage", value=10, step=100)
        cylinders = c5.number_input("cylinders", value=6, step=1)
        doors = c6.number_input("doors", value=4, step=1)

        c7, c8, c9 = st.columns(3)
        fuel = c7.text_input("fuel", value="Gasoline")
        transmission = c8.text_input("transmission", value="8-Speed Automatic")
        drivetrain = c9.text_input("drivetrain", value="Four-wheel Drive")

        c10, c11, c12 = st.columns(3)
        trim = c10.text_input("trim", value="Series II")
        body = c11.text_input("body", value="SUV")
        engine = c12.text_input("engine", value="24V GDI DOHC Twin Turbo")

        c13, c14 = st.columns(2)
        exterior_color = c13.text_input("exterior_color", value="White")
        interior_color = c14.text_input("interior_color", value="Black")

        submitted = st.form_submit_button("Predict price")

    if submitted:
        row = {
            "name": name,
            "description": description,
            "make": make,
            "model": model_name,
            "year": year,
            "engine": engine,
            "cylinders": cylinders,
            "fuel": fuel,
            "mileage": mileage,
            "transmission": transmission,
            "trim": trim,
            "body": body,
            "doors": doors,
            "exterior_color": exterior_color,
            "interior_color": interior_color,
            "drivetrain": drivetrain,
        }
        df_one = pd.DataFrame([row])
        pred = predict_price(df_one)[0]
        st.success(f"Estimated price: {fmt_money(pred)}")

        # Rough uncertainty band using test RMSE if available
        if metrics.get("model", {}).get("RMSE"):
            rmse = metrics["model"]["RMSE"]
            lo = max(0, pred - rmse)
            hi = pred + rmse
            st.caption(f"Rough ±RMSE band: {fmt_money(lo)} — {fmt_money(hi)}")

# ---------- TAB 2: Batch ----------
with tab2:
    st.subheader("Upload a CSV to score")
    st.caption("Columns can be in any order. Required at least: make, model, year. Others optional.")
    up = st.file_uploader("CSV file", type=["csv"])

    if up is not None:
        try:
            df_in = pd.read_csv(up)
            df_scored = df_in.copy()
            preds = predict_price(df_in)
            df_scored["predicted_price"] = preds
            st.dataframe(df_scored.head(20), use_container_width=True)

            csv = df_scored.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download predictions as CSV",
                data=csv,
                file_name="vehicle_price_predictions.csv",
                mime="text/csv"
            )
        except Exception as e:
            st.error(f"Failed to score CSV: {e}")
