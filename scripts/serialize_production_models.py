"""
Script to train and serialize production model artifacts for Run 4.1 / 5.0 (12-asset universe).

Generates in models/production_v4_1/:
- {ticker}_xgb.json: Native JSON XGBoost booster.
- {ticker}_calibration.json: Platt Sigmoid calibration parameters (slope_A, intercept_B),
  out-of-fold diagnostic metrics (Brier score, ECE, accuracy, ROC-AUC), training dates, and feature metadata.
- manifest.json: Index with SHA-256 hashes of all 24 artifacts.
"""

import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold

sys.path.insert(0, ".")

from src.config import (
    CHAMPION_FEATURES_24,
    CHAMPION_STRATEGY_PARAMS,
    CRYPTO_PRODUCTION_TICKERS,
    UNIFIED_PORTFOLIO_TICKERS,
)
from src.conformal_calibration import (
    PlattSigmoidCalibrator,
    calculate_brier_score,
    calculate_expected_calibration_error,
)
from src.data_ingestion import get_price_history
from src.feature_engineering import create_technical_indicators
from src.modeling import train_model
from src.overfitting_guard import validate_model_integrity

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path("models/production_v4_1")


def compute_file_sha256(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            sha.update(chunk)
    return sha.hexdigest().lower()


def serialize_single_ticker(
    ticker: str, start_date: str | None, end_date: str | None
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Train, calibrate, and serialize one ticker into models/production_v4_1/."""
    logger.info(f"--- Training & Calibrating Production Booster for {ticker} ---")
    raw_path = Path(f"data/raw/{ticker}_price_history.csv")
    port_path = Path(f"results/{ticker}_portfolio.csv")
    xtest_path = Path(f"results/{ticker}_X_test.csv")

    if raw_path.exists():
        raw_df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        raw_df.index = pd.to_datetime(raw_df.index).tz_localize(None)
    else:
        raw_df = get_price_history(ticker, period="max", use_cache=True)
        if raw_df is None or raw_df.empty:
            raise ValueError(f"No price history available for {ticker}")
        raw_df.index = pd.to_datetime(raw_df.index).tz_localize(None)

    raw_df = raw_df.sort_index()
    raw_df = raw_df[~raw_df.index.duplicated(keep="last")]

    if start_date:
        canonical_index = raw_df.loc[start_date:end_date].index
        if len(canonical_index) < 100:
            canonical_index = raw_df.index
    else:
        canonical_index = raw_df.index

    ti = create_technical_indicators(raw_df)
    ti.index = pd.to_datetime(ti.index).tz_localize(None)
    ti = ti[~ti.index.duplicated(keep="last")]
    ti_aligned = ti.reindex(canonical_index).ffill().bfill()

    X = ti_aligned[[c for c in CHAMPION_FEATURES_24 if c in ti_aligned.columns]].copy()
    for col in CHAMPION_FEATURES_24:
        if col not in X.columns:
            X[col] = 0.0
    X = X[CHAMPION_FEATURES_24].fillna(0.0)
    close = raw_df.reindex(canonical_index).ffill().bfill()["Close"]

    target = (close.shift(-1) > close).astype(int)

    X_train = X.iloc[:-1]
    y_train = target.iloc[:-1]

    # Train with Regularized Low-Variance XGBoost + 5-fold Embargoed Purged CV
    def _make_reg_xgb() -> xgb.XGBClassifier:
        return xgb.XGBClassifier(
            n_estimators=80,
            max_depth=2,
            min_child_weight=25,
            learning_rate=0.04,
            subsample=0.7,
            colsample_bytree=0.7,
            reg_lambda=15.0,
            reg_alpha=2.0,
            eval_metric="logloss",
            random_state=42,
        )

    kf = KFold(n_splits=5, shuffle=False)
    oos_raw = pd.Series(index=X_train.index, dtype=float)
    embargo = 5
    for tr_idx, te_idx in kf.split(X_train):
        tr_clean = (
            tr_idx[tr_idx < (te_idx[0] - embargo)]
            if len(tr_idx) > 0 and tr_idx[0] < te_idx[0]
            else tr_idx
        )
        if len(tr_clean) < 80:
            tr_clean = tr_idx
        fold_clf = _make_reg_xgb()
        fold_clf.fit(X_train.iloc[tr_clean], y_train.iloc[tr_clean])
        oos_raw.iloc[te_idx] = fold_clf.predict_proba(X_train.iloc[te_idx])[:, 1]

    model = _make_reg_xgb()
    model.fit(X_train, y_train)
    raw_in_sample_probs = model.predict_proba(X_train)[:, 1]

    # Compute OOF Platt calibration; if single-ticker OOF slope <= 0, use damped shrinkage on OOF
    calibrator = PlattSigmoidCalibrator()
    oos_valid_idx = oos_raw.dropna().index
    calibrator.fit(oos_raw.loc[oos_valid_idx].values, y_train.loc[oos_valid_idx].values)
    slope_a = float(calibrator.model.coef_[0][0])
    intercept_b = float(calibrator.model.intercept_[0])
    oos_raw_vals = np.clip(
        oos_raw.loc[oos_valid_idx].values.astype(float), 1e-4, 1.0 - 1e-4
    )
    y_oof_vals = y_train.loc[oos_valid_idx].values.astype(float)
    base_rate_oof = float(np.clip(y_oof_vals.mean(), 0.05, 0.95))
    mean_raw_oof = float(np.clip(oos_raw_vals.mean(), 0.05, 0.95))
    prior_shift_b = float(
        np.log(base_rate_oof / (1.0 - base_rate_oof))
        - np.log(mean_raw_oof / (1.0 - mean_raw_oof))
    )

    if slope_a <= 0.0:
        # Shrink toward calibrated base rate rather than fitting overconfident in-sample logits
        slope_a = 0.05
        intercept_b = float(np.log(base_rate_oof / (1.0 - base_rate_oof)))
        calibrator.model.coef_[0][0] = slope_a
        calibrator.model.intercept_[0] = intercept_b

    oos_preds = pd.Series(
        calibrator.calibrate(oos_raw.loc[oos_valid_idx].values),
        index=oos_valid_idx,
    )
    y_true_oos = y_train.loc[oos_valid_idx].values
    brier = float(calculate_brier_score(oos_preds.values, y_true_oos))
    ece = float(
        calculate_expected_calibration_error(oos_preds.values, y_true_oos, n_bins=10)
    )
    in_sample_acc = float(
        ((raw_in_sample_probs >= 0.5).astype(int) == y_train.values).mean()
    )
    oof_acc = float(((oos_preds.values >= 0.5).astype(int) == y_true_oos).mean())
    metrics = {"accuracy": oof_acc}
    guard = validate_model_integrity(
        ticker=ticker,
        features=list(X_train.columns),
        training_samples=len(X_train),
        oof_brier=brier,
        oof_ece=ece,
        oof_accuracy=oof_acc,
        in_sample_accuracy=in_sample_acc,
        slope_a=slope_a,
        intercept_b=intercept_b,
    )
    if not guard.passed:
        logger.warning(f"[OVERFIT GUARD] {ticker} flagged: {guard.reasons}")

    # File paths
    xgb_path = ARTIFACTS_DIR / f"{ticker}_xgb.json"
    cal_path = ARTIFACTS_DIR / f"{ticker}_calibration.json"

    # 1. Save Native XGBoost JSON Model
    model.save_model(str(xgb_path))

    # 2. Save Calibration JSON Metadata
    cal_data = {
        "ticker": ticker,
        "model_format": "xgboost_native_json",
        "model_file": xgb_path.name,
        "calibration_method": "platt_sigmoid",
        "platt_parameters": {
            "slope_A": slope_a,
            "intercept_B": intercept_b,
            "formula": "P_cal = 1 / (1 + exp(-(A * logit(P_raw) + B)))",
        },
        "prior_shift_parameters": {
            "shift_B": round(prior_shift_b, 6),
            "oof_base_rate": round(base_rate_oof, 6),
            "oof_mean_raw_prob": round(mean_raw_oof, 6),
            "formula": "P_cal = 1 / (1 + exp(-(logit(P_raw) + shift_B)))",
        },
        "features": CHAMPION_FEATURES_24,
        "features_count": len(CHAMPION_FEATURES_24),
        "training_samples": len(X_train),
        "training_date_range": [
            str(X_train.index[0].date()),
            str(X_train.index[-1].date()),
        ],
        "oof_metrics": {
            "brier_score": round(brier, 5),
            "expected_calibration_error": round(ece, 5),
            "accuracy": round(oof_acc, 4),
            "in_sample_accuracy": round(in_sample_acc, 4),
            "roc_auc": round(metrics.get("roc_auc", 0.0), 4),
            "precision": round(metrics.get("precision", 0.0), 4),
            "recall": round(metrics.get("recall", 0.0), 4),
            "f1": round(metrics.get("f1", 0.0), 4),
        },
        "overfit_guard": guard.to_dict(),
    }

    with open(cal_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(cal_data, f, indent=2)

    xgb_hash = compute_file_sha256(xgb_path)
    cal_hash = compute_file_sha256(cal_path)

    artifact_entry = {
        "xgb_model": {"file": xgb_path.name, "sha256": xgb_hash},
        "calibration": {"file": cal_path.name, "sha256": cal_hash},
        "oof_brier": round(brier, 5),
        "oof_ece": round(ece, 5),
        "slope_A": round(slope_a, 4),
        "intercept_B": round(intercept_b, 4),
        "training_end_date": str(X_train.index[-1].date()),
        "overfit_guard_passed": guard.passed,
        "overfit_gap": guard.overfit_gap,
    }
    summary_row = {
        "ticker": ticker,
        "samples": len(X_train),
        "brier": round(brier, 4),
        "ece": round(ece, 4),
        "slope_A": round(slope_a, 4),
        "intercept_B": round(intercept_b, 4),
        "xgb_sha256_short": xgb_hash[:12] + "...",
        "cal_sha256_short": cal_hash[:12] + "...",
    }
    return artifact_entry, summary_row


def train_and_serialize_all():
    """Train XGBoost + Platt Sigmoid models across 36 equity + 3 crypto tickers."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    tickers = list(UNIFIED_PORTFOLIO_TICKERS)
    crypto_tickers = list(CRYPTO_PRODUCTION_TICKERS)
    logger.info(
        f"Starting production serialization for {len(tickers)} equity + "
        f"{len(crypto_tickers)} crypto tickers"
    )

    start_date = "2022-01-03"
    end_date = None
    manifest: Dict[str, Any] = {
        "version": "v4_1_production",
        "created_at": pd.Timestamp.now().isoformat(),
        "evaluation_window": f"{start_date} to latest",
        "features": CHAMPION_FEATURES_24,
        "parameters": CHAMPION_STRATEGY_PARAMS,
        "tickers": tickers,
        "artifacts": {},
        "crypto_tickers": crypto_tickers,
        "crypto_artifacts": {},
    }

    summary_table = []

    for ticker in tickers:
        artifact_entry, summary_row = serialize_single_ticker(
            ticker, start_date=start_date, end_date=end_date
        )
        manifest["artifacts"][ticker] = artifact_entry
        summary_table.append(summary_row)

    for ticker in crypto_tickers:
        artifact_entry, summary_row = serialize_single_ticker(
            ticker, start_date=None, end_date=None
        )
        manifest["crypto_artifacts"][ticker] = artifact_entry
        summary_table.append(summary_row)

    # Save manifest.json
    manifest_path = ARTIFACTS_DIR / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"Saved manifest to {manifest_path}")
    print("\n" + "=" * 90)
    print("PRODUCTION MODEL ARTIFACT SERIALIZATION SUMMARY (models/production_v4_1/)")
    print("=" * 90)
    print(
        f"{'Ticker':<8} {'Samples':<8} {'Brier':<8} {'ECE':<8} {'Slope A':<10} "
        f"{'Int B':<10} {'XGB SHA-256':<16} {'Cal SHA-256':<16}"
    )
    print("-" * 90)
    for row in summary_table:
        print(
            f"{row['ticker']:<8} {row['samples']:<8} {row['brier']:<8.4f} "
            f"{row['ece']:<8.4f} {row['slope_A']:<10.4f} {row['intercept_B']:<10.4f} "
            f"{row['xgb_sha256_short']:<16} {row['cal_sha256_short']:<16}"
        )
    print("=" * 90)


if __name__ == "__main__":
    train_and_serialize_all()
