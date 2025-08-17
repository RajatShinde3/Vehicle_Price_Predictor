# Vehicle Price Prediction — 3‑Hour Baseline

This is a **minimal, internship‑friendly** baseline you can finish in ~2–3 hours.

## What you get
- `train.py`: trains a baseline model (Ridge + OneHot + TF‑IDF) and saves it to `model.joblib`
- `predict.py`: loads the model and predicts for a single JSON input or a CSV
- `requirements.txt`: small dependency list
- `run.sh`: handy commands to train and predict

## Quick Start

1) Put your dataset as `vehicles.csv` in this folder (or pass `--csv path/to/file.csv`).  
   Required columns: `price`. Useful: `name, description, make, model, year, mileage, cylinders, fuel, transmission, trim, body, doors, exterior_color, interior_color, drivetrain, engine`.

2) Install:
```bash
pip install -r requirements.txt
```

3) Train (auto-detects a time-based split using latest `year` if present; otherwise random split):
```bash
python train.py --csv vehicles.csv
```

4) Predict on one sample via JSON:
```bash
python predict.py --json sample.json
```

5) Or predict for a CSV (same column names as training data, without `price`):
```bash
python predict.py --csv samples_to_score.csv --out preds.csv
```

### Notes
- Target is `log1p(price)` (handles skew). We report MAE/RMSE/R² on original price scale.
- Two baselines are printed:
  - Global median price
  - Median by (make, model, year) falling back to global median
- Model + preprocessor are saved together in `model.joblib`.

---
