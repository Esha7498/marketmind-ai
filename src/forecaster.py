"""
ML Forecasting module.

  - Builds lag + rolling features from daily_stats
  - Trains one XGBoost model per section (serialised to disk)
  - Generates 7-day ahead forecasts
  - Produces SHAP waterfall explanations
  - Isolation Forest anomaly detection on recent patterns
"""
import pickle
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional

from src.config import MODELS_DIR, GUARDIAN_SECTIONS, FORECAST_HORIZON, MIN_TRAIN_DAYS
from src.database import get_daily_stats_df

warnings.filterwarnings("ignore")


# ─── Feature engineering ──────────────────────────────────────────────────────

def build_features(df: pd.DataFrame, section: str) -> pd.DataFrame:
    """
    From a daily_stats DataFrame, build lag/rolling features for one section.
    Returns a feature matrix ready for XGBoost.
    """
    sec = df[df["section"] == section].copy()
    sec["date"] = pd.to_datetime(sec["date"])
    sec = sec.sort_values("date").reset_index(drop=True)

    if len(sec) < MIN_TRAIN_DAYS:
        return pd.DataFrame()

    sec["dow"]        = sec["date"].dt.dayofweek
    sec["month"]      = sec["date"].dt.month
    sec["is_weekend"] = (sec["dow"] >= 5).astype(int)
    sec["lag_1"]      = sec["article_count"].shift(1)
    sec["lag_3"]      = sec["article_count"].shift(3)
    sec["lag_7"]      = sec["article_count"].shift(7)
    sec["roll_mean_7"] = sec["article_count"].shift(1).rolling(7).mean()
    sec["roll_std_7"]  = sec["article_count"].shift(1).rolling(7).std().fillna(0)
    sec["sent_lag_1"]  = sec["avg_positive"].shift(1) - sec["avg_negative"].shift(1)
    sec["sent_roll_7"] = sec["sent_lag_1"].rolling(7).mean()

    sec = sec.dropna()
    return sec


FEATURES = [
    "dow", "month", "is_weekend",
    "lag_1", "lag_3", "lag_7",
    "roll_mean_7", "roll_std_7",
    "sent_lag_1", "sent_roll_7",
]
TARGET = "article_count"


# ─── Train ────────────────────────────────────────────────────────────────────

def train_section_model(section: str) -> Optional[object]:
    """Train and save an XGBoost model for one section. Returns model or None."""
    from xgboost import XGBRegressor

    df  = get_daily_stats_df()
    sec = build_features(df, section)

    if sec.empty:
        print(f"  [Forecast] Not enough data for {section}, skipping.")
        return None

    X = sec[FEATURES]
    y = sec[TARGET]

    # Simple time-series split — last 7 days as validation
    split = max(1, len(X) - FORECAST_HORIZON)
    X_tr, X_val = X.iloc[:split], X.iloc[split:]
    y_tr, y_val = y.iloc[:split], y.iloc[split:]

    model = XGBRegressor(
        n_estimators    = 200,
        max_depth       = 4,
        learning_rate   = 0.05,
        subsample       = 0.8,
        colsample_bytree= 0.8,
        random_state    = 42,
        verbosity       = 0,
    )
    model.fit(X_tr, y_tr,
              eval_set=[(X_val, y_val)],
              verbose=False)

    # Metrics
    if len(X_val) > 0:
        preds = model.predict(X_val)
        mape  = np.mean(np.abs((y_val.values - preds) / (y_val.values + 1e-6))) * 100
        print(f"  [Forecast] {section} — val MAPE: {mape:.1f}%  (n={len(y_tr)})")

    # Save
    path = MODELS_DIR / f"xgb_{section}.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)

    return model


def train_all():
    print("[Forecast] Training models ...")
    for section in GUARDIAN_SECTIONS:
        train_section_model(section)
    print("[Forecast] All models trained.")


# ─── Predict ──────────────────────────────────────────────────────────────────

def _load_model(section: str):
    path = MODELS_DIR / f"xgb_{section}.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def forecast_section(section: str) -> Dict:
    """
    Return a dict with:
      - dates: list of future date strings
      - predicted: list of predicted counts
      - historical: recent 14 days actual counts
      - metrics: MAPE, R2
    """
    from sklearn.metrics import r2_score

    model = _load_model(section)
    df    = get_daily_stats_df()
    sec   = build_features(df, section)

    if model is None or sec.empty:
        return {"error": f"Model for {section} not available. Run bootstrap first."}

    last_row   = sec.iloc[-1].copy()
    last_count = sec["article_count"].values[-14:].tolist()
    last_dates = sec["date"].values[-14:]

    future_dates  = []
    future_preds  = []
    rolling_buffer = list(sec["article_count"].values)
    sent_buffer    = list(sec["sent_lag_1"].values)

    import datetime
    last_date = pd.to_datetime(sec["date"].iloc[-1])

    for i in range(1, FORECAST_HORIZON + 1):
        next_date = last_date + pd.Timedelta(days=i)

        lag_1 = rolling_buffer[-1]
        lag_3 = rolling_buffer[-3] if len(rolling_buffer) >= 3 else lag_1
        lag_7 = rolling_buffer[-7] if len(rolling_buffer) >= 7 else lag_1

        row = {
            "dow":         next_date.dayofweek,
            "month":       next_date.month,
            "is_weekend":  int(next_date.dayofweek >= 5),
            "lag_1":       lag_1,
            "lag_3":       lag_3,
            "lag_7":       lag_7,
            "roll_mean_7": np.mean(rolling_buffer[-7:]),
            "roll_std_7":  np.std(rolling_buffer[-7:]),
            "sent_lag_1":  sent_buffer[-1] if sent_buffer else 0,
            "sent_roll_7": np.mean(sent_buffer[-7:]) if len(sent_buffer) >= 7 else 0,
        }

        pred = float(model.predict(pd.DataFrame([row])[FEATURES])[0])
        pred = max(0, round(pred))
        future_dates.append(next_date.strftime("%Y-%m-%d"))
        future_preds.append(pred)
        rolling_buffer.append(pred)
        sent_buffer.append(sent_buffer[-1] if sent_buffer else 0)

    # Val metrics
    X_val  = sec[FEATURES].iloc[-FORECAST_HORIZON:]
    y_val  = sec[TARGET].iloc[-FORECAST_HORIZON:]
    y_pred = model.predict(X_val)
    mape   = float(np.mean(np.abs((y_val.values - y_pred) / (y_val.values + 1))) * 100)
    r2     = float(r2_score(y_val, y_pred)) if len(y_val) > 1 else 0.0

    return {
        "section":    section,
        "hist_dates": [str(d)[:10] for d in last_dates],
        "hist_counts": [int(c) for c in last_count],
        "pred_dates":  future_dates,
        "pred_counts": future_preds,
        "mape":        round(mape, 1),
        "r2":          round(r2, 3),
    }


# ─── SHAP ─────────────────────────────────────────────────────────────────────

def get_shap_values(section: str) -> Tuple[Optional[object], Optional[pd.DataFrame]]:
    """Return (shap_explainer, feature_df_for_last_row) or (None, None)."""
    import shap
    model = _load_model(section)
    df    = get_daily_stats_df()
    sec   = build_features(df, section)

    if model is None or sec.empty:
        return None, None

    explainer = shap.TreeExplainer(model)
    X         = sec[FEATURES].iloc[-1:]
    return explainer, X


# ─── Anomaly detection ────────────────────────────────────────────────────────

def detect_anomalies(days_back: int = 14) -> pd.DataFrame:
    """
    Isolation Forest on recent daily_stats.
    Returns rows flagged as anomalies with their scores.
    """
    from sklearn.ensemble import IsolationForest

    df = get_daily_stats_df()
    df["date"] = pd.to_datetime(df["date"])
    cutoff = df["date"].max() - pd.Timedelta(days=days_back * 3)
    df = df[df["date"] >= cutoff].copy()

    if len(df) < 10:
        return pd.DataFrame()

    features = df[["article_count", "avg_positive", "avg_negative"]].fillna(0)
    iso = IsolationForest(contamination=0.1, random_state=42)
    df["anomaly_score"] = iso.fit_predict(features)
    df["is_anomaly"]    = df["anomaly_score"] == -1

    recent = df[df["date"] >= df["date"].max() - pd.Timedelta(days=days_back)]
    return recent[recent["is_anomaly"]][["date","section","article_count","is_anomaly"]]
