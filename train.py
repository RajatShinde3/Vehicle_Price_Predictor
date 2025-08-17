import argparse, json, warnings, math
from datetime import datetime
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from joblib import dump

warnings.filterwarnings("ignore", category=UserWarning)

CURRENT_YEAR = datetime.now().year

# ---------- Helpers ----------
def safe_intersect(cols, candidates):
    return [c for c in candidates if c in cols]

def _to_numeric_series(s):
    # remove commas and non-numeric symbols, keep digits, dot, minus
    return pd.to_numeric(
        s.astype(str).str.replace(r"[^0-9\.\-]", "", regex=True),
        errors="coerce"
    )

def add_age_and_clean(df):
    """Transformer: fix text NaNs, coerce numerics, add 'age'."""
    df = df.copy()

    # text
    for col in ["name", "description"]:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()

    # numeric-ish
    for col in ["year", "mileage", "cylinders", "doors"]:
        if col in df.columns:
            df[col] = _to_numeric_series(df[col])

    # age
    if "year" in df.columns:
        df["age"] = CURRENT_YEAR - df["year"]

    return df

def time_based_split(df):
    if "year" not in df.columns:
        return None
    years = pd.to_numeric(df["year"], errors="coerce").dropna().astype(int)
    if years.empty:
        return None
    max_year = years.max()
    mask = (pd.to_numeric(df["year"], errors="coerce") == max_year)
    if mask.mean() < 0.1:
        return None
    return max_year

def group_median_predict(train_df, test_df, keys=("make","model","year")):
    keys = [k for k in keys if k in train_df.columns and k in test_df.columns]
    global_median = train_df["price"].median()
    if not keys:
        return np.full(len(test_df), global_median)

    grp = train_df.groupby(keys)["price"].median()
    preds = []
    for _, row in test_df.iterrows():
        tup = tuple(row.get(k, np.nan) for k in keys)
        preds.append(grp.get(tup, global_median))
    return np.array(preds)

def build_pipeline(feature_cols):
    numeric_cols = safe_intersect(feature_cols, ["age", "mileage", "cylinders", "doors"])
    categorical_cols = safe_intersect(feature_cols, [
        "make","model","fuel","transmission","trim","body","drivetrain",
        "exterior_color","interior_color","engine"
    ])
    text_name = "name" if "name" in feature_cols else None
    text_desc = "description" if "description" in feature_cols else None

    transformers = []
    if numeric_cols:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=False))
        ]), numeric_cols))

    if categorical_cols:
        # scikit-learn 1.2+ uses sparse_output; 1.1 uses sparse
        try:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        except TypeError:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse=True)
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", ohe)
        ]), categorical_cols))

    if text_name:
        transformers.append(("name_tfidf",
            TfidfVectorizer(lowercase=True, max_features=1000, ngram_range=(1,2), min_df=1, stop_words="english"),
            text_name))

    if text_desc:
        transformers.append(("desc_tfidf",
            TfidfVectorizer(lowercase=True, max_features=1500, ngram_range=(1,2), min_df=1, stop_words="english"),
            text_desc))

    preprocessor = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3)
    model = Ridge(alpha=1.0)

    pipe = Pipeline([
        ("clean", FunctionTransformer(add_age_and_clean, validate=False)),  # <-- no lambda
        ("prep", preprocessor),
        ("model", model)
    ])
    return pipe

def evaluate(y_true_price, y_pred_price, label):
    mae = mean_absolute_error(y_true_price, y_pred_price)
    rmse = math.sqrt(mean_squared_error(y_true_price, y_pred_price))
    r2 = r2_score(y_true_price, y_pred_price)
    print(f"[{label}]  MAE: {mae:,.2f} | RMSE: {rmse:,.2f} | R2: {r2:.3f}")
    return {"MAE": mae, "RMSE": rmse, "R2": r2}

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="vehicles.csv", help="Path to CSV with data")
    ap.add_argument("--target", type=str, default="price", help="Target column name")
    ap.add_argument("--out_model", type=str, default="model.joblib", help="Where to save the trained model")
    ap.add_argument("--metrics_out", type=str, default="metrics.json", help="Where to save metrics JSON")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if args.target not in df.columns:
        raise ValueError(f"Target '{args.target}' not found in CSV. Found: {df.columns.tolist()}")

    # valid prices only
    df = df.copy()
    df = df[pd.to_numeric(df[args.target], errors="coerce").notna()]
    df[args.target] = pd.to_numeric(df[args.target], errors="coerce")
    df = df[df[args.target] > 0]

    feature_cols = [c for c in df.columns if c != args.target]

    holdout_year = time_based_split(df)
    if holdout_year is not None:
        print(f"Using time-based split. Hold-out year: {holdout_year}")
        train_df = df[pd.to_numeric(df["year"], errors="coerce") < holdout_year]
        test_df  = df[pd.to_numeric(df["year"], errors="coerce") == holdout_year]
    else:
        print("Using random 80/20 split (no reliable 'year' holdout).")
        train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    print("\nBaselines:")
    gmed = train_df[args.target].median()
    base1 = evaluate(test_df[args.target].values, np.full(len(test_df), gmed), "Global Median")
    base2 = evaluate(test_df[args.target].values, group_median_predict(train_df, test_df, keys=("make","model","year")), "Median by (make,model,year)")

    y_train = np.log1p(train_df[args.target].values)
    y_test  = test_df[args.target].values

    pipe = build_pipeline(feature_cols)
    pipe.fit(train_df.drop(columns=[args.target]), y_train)

    y_pred_test = np.expm1(pipe.predict(test_df.drop(columns=[args.target])))
    print("\nModel performance:")
    model_metrics = evaluate(y_test, y_pred_test, "Ridge + OHE + TFIDF")

    dump(pipe, args.out_model)  # now picklable on Windows
    out = {
        "split": "time" if holdout_year is not None else "random",
        "holdout_year": int(holdout_year) if holdout_year is not None else None,
        "baselines": {"global_median": base1, "group_median": base2},
        "model": model_metrics
    }
    with open(args.metrics_out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved model to {args.out_model} and metrics to {args.metrics_out}")

if __name__ == "__main__":
    main()
