import argparse, json, os, warnings, math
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

def safe_intersect(cols, candidates):
    return [c for c in candidates if c in cols]

def add_age(df):
    if 'year' in df.columns:
        df = df.copy()
        df['age'] = CURRENT_YEAR - pd.to_numeric(df['year'], errors='coerce')
    return df

def time_based_split(df):
    if 'year' not in df.columns:
        return None
    years = pd.to_numeric(df['year'], errors='coerce').dropna().astype(int)
    if years.empty:
        return None
    max_year = years.max()
    # Require at least 10% of data to be in the holdout
    mask = (pd.to_numeric(df['year'], errors='coerce') == max_year)
    if mask.mean() < 0.1:
        return None
    return max_year

def group_median_predict(train_df, test_df, keys=('make','model','year')):
    keys = [k for k in keys if k in train_df.columns and k in test_df.columns]
    global_median = train_df['price'].median()
    if not keys:
        return np.full(len(test_df), global_median)

    grp = train_df.groupby(keys)['price'].median()
    # Align to test
    preds = []
    for _, row in test_df.iterrows():
        tup = tuple(row[k] for k in keys)
        if tup in grp:
            preds.append(grp[tup])
        else:
            preds.append(global_median)
    return np.array(preds)

def build_pipeline(feature_cols):
    numeric_cols = safe_intersect(feature_cols, ['age', 'mileage', 'cylinders', 'doors'])
    categorical_cols = safe_intersect(feature_cols, [
        'make','model','fuel','transmission','trim','body','drivetrain',
        'exterior_color','interior_color','engine'
    ])
    text_name = 'name' if 'name' in feature_cols else None
    text_desc = 'description' if 'description' in feature_cols else None

    transformers = []
    if numeric_cols:
        transformers.append(('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler(with_mean=False))  # works with sparse concat
        ]), numeric_cols))

    if categorical_cols:
        transformers.append(('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('ohe', OneHotEncoder(handle_unknown='ignore', sparse=True))
        ]), categorical_cols))

    if text_name:
        transformers.append(('name_tfidf',
            TfidfVectorizer(lowercase=True, max_features=1000, ngram_range=(1,2), min_df=2, stop_words='english'),
            text_name))

    if text_desc:
        transformers.append(('desc_tfidf',
            TfidfVectorizer(lowercase=True, max_features=1500, ngram_range=(1,2), min_df=3, stop_words='english'),
            text_desc))

    preprocessor = ColumnTransformer(transformers, remainder='drop', sparse_threshold=0.3)

    model = Ridge(alpha=1.0, random_state=None)

    pipe = Pipeline([
        ('add_age', FunctionTransformer(lambda X: add_age(X), validate=False)),
        ('prep', preprocessor),
        ('model', model)
    ])
    return pipe

def evaluate(y_true_price, y_pred_price, label):
    mae = mean_absolute_error(y_true_price, y_pred_price)
    rmse = math.sqrt(mean_squared_error(y_true_price, y_pred_price))
    r2 = r2_score(y_true_price, y_pred_price)
    print(f"[{label}]  MAE: {mae:,.2f} | RMSE: {rmse:,.2f} | R2: {r2:.3f}")
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2}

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

    # Basic sanity: drop obvious invalid prices
    df = df.copy()
    df = df[pd.to_numeric(df[args.target], errors='coerce').notna()]
    df[args.target] = pd.to_numeric(df[args.target], errors='coerce')
    df = df[df[args.target] > 0]

    feature_cols = [c for c in df.columns if c != args.target]

    # Create split
    holdout_year = time_based_split(df)
    if holdout_year is not None:
        print(f"Using time-based split. Hold-out year: {holdout_year}")
        train_df = df[pd.to_numeric(df['year'], errors='coerce') < holdout_year]
        test_df  = df[pd.to_numeric(df['year'], errors='coerce') == holdout_year]
    else:
        print("Using random 80/20 split (no reliable 'year' holdout).")
        train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    # Baselines
    print("\nBaselines:")
    gmed = train_df[args.target].median()
    baseline_global = np.full(len(test_df), gmed)
    base1 = evaluate(test_df[args.target].values, baseline_global, "Global Median")

    baseline_group = group_median_predict(train_df, test_df, keys=('make','model','year'))
    base2 = evaluate(test_df[args.target].values, baseline_group, "Median by (make,model,year)")

    # Train model on log(price)
    y_train = np.log1p(train_df[args.target].values)
    y_test  = test_df[args.target].values

    pipe = build_pipeline(feature_cols)
    pipe.fit(train_df.drop(columns=[args.target]), y_train)

    # Predict back to price scale
    y_pred_test = np.expm1(pipe.predict(test_df.drop(columns=[args.target])))
    print("\nModel performance:")
    model_metrics = evaluate(y_test, y_pred_test, "Ridge + OHE + TFIDF")

    # Save model & metrics
    dump(pipe, args.out_model)
    out = {
        'split': 'time' if holdout_year is not None else 'random',
        'holdout_year': int(holdout_year) if holdout_year is not None else None,
        'baselines': {'global_median': base1, 'group_median': base2},
        'model': model_metrics
    }
    with open(args.metrics_out, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved model to {args.out_model} and metrics to {args.metrics_out}")

if __name__ == "__main__":
    main()
