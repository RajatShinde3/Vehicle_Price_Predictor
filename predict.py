import argparse, json, sys
import pandas as pd
import numpy as np
from joblib import load

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="model.joblib", help="Path to saved model")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--json", type=str, help="Path to a JSON file with a single record")
    group.add_argument("--csv", type=str, help="Path to a CSV with rows to score")
    ap.add_argument("--out", type=str, default=None, help="Path to write CSV of predictions")
    args = ap.parse_args()

    pipe = load(args.model)

    if args.json:
        with open(args.json, 'r') as f:
            data = json.load(f)
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            raise ValueError("JSON must contain a single JSON object (one record).")
        preds = np.expm1(pipe.predict(df))
        print(f"Predicted price: {float(preds[0]):,.2f} USD")
    else:
        df = pd.read_csv(args.csv)
        preds = np.expm1(pipe.predict(df))
        out_df = df.copy()
        out_df['predicted_price'] = preds
        if args.out:
            out_df.to_csv(args.out, index=False)
            print(f"Wrote predictions to {args.out}")
        else:
            print(out_df.head())

if __name__ == "__main__":
    main()
