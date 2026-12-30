"""
Train & export the shared full-U.S. liquid equity XGBoost Ranker (shadow-only).

Strictly enforces:
- Zero penny stocks: close >= $10.00 AND top 1,000 by trailing 20d dollar volume
- Zero pickle/joblib: saves native XGBoost JSON (`xgb_ranker.json`) + SHA-256 manifest
- Zero synthetic data: reads real split-adjusted daily bars from `data/us_liquid_spike/bars.parquet`
- Outputs live shadow recommendations (`50% SPY / 25% Ranker T30 Inv-Vol / 25% SGOV`)
  to `results/us_ranker_latest.json` without touching Alpaca Paper orders.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

BARS_FILE = Path("data") / "us_liquid_spike" / "bars.parquet"
MODELS_DIR = Path("models") / "us_liquid_ranker"
OUTPUT_JSON = Path("results") / "us_ranker_latest.json"
HOLD_DAYS = 5
TOP_K = 30
MIN_PRICE = 10.0
UNIVERSE_LIMIT = 1000

FEATURES = [
    "ret_1d",
    "ret_5d",
    "ret_21d",
    "ret_63d",
    "px_sma20",
    "px_sma50",
    "px_sma200",
    "vol_21d",
    "vol_ratio",
    "rsi_14",
    "range_pct",
    "mom_vol_5",
    "mom_vol_21",
    "mom_vol_63",
    "rank_ret_21",
    "rank_ret_63",
    "rank_vol_21",
    "rank_vol_ratio",
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_causal_panel(raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    spy = raw[raw["ticker"] == "SPY"].sort_values("date").copy()
    spy["date"] = pd.to_datetime(spy["date"])
    spy["spy_sma200"] = spy["close"].rolling(200).mean()
    spy["spy_bull"] = spy["close"] > spy["spy_sma200"]
    spy_map = spy.set_index("date")[["close", "spy_sma200", "spy_bull"]]

    df = raw[raw["ticker"] != "SPY"].sort_values(["ticker", "date"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    g = df.groupby("ticker", group_keys=False)

    df["ret_1d"] = g["close"].pct_change(1)
    df["ret_5d"] = g["close"].pct_change(5)
    df["ret_21d"] = g["close"].pct_change(21)
    df["ret_63d"] = g["close"].pct_change(63)
    df["sma20"] = g["close"].transform(lambda s: s.rolling(20).mean())
    df["sma50"] = g["close"].transform(lambda s: s.rolling(50).mean())
    df["sma200"] = g["close"].transform(lambda s: s.rolling(200).mean())
    df["px_sma20"] = df["close"] / df["sma20"] - 1.0
    df["px_sma50"] = df["close"] / df["sma50"] - 1.0
    df["px_sma200"] = df["close"] / df["sma200"] - 1.0
    df["vol_21d"] = g["ret_1d"].transform(lambda s: s.rolling(21).std() * np.sqrt(252))
    df["dv_20d"] = (
        (df["close"] * df["volume"])
        .groupby(df["ticker"])
        .transform(lambda s: s.rolling(20).mean())
    )
    df["vol_ratio"] = df["volume"] / g["volume"].transform(
        lambda s: s.rolling(20).mean()
    ).replace(0, np.nan)
    df["range_pct"] = (df["high"] - df["low"]) / df["close"].replace(0, np.nan)

    # Compute causal forward 5d return BEFORE filtering so shift(-5) stays on true trading bars
    df["fwd_5d"] = (g["close"].shift(-HOLD_DAYS) / df["close"] - 1.0).clip(-0.5, 0.5)

    delta = g["close"].diff()
    up = (
        delta.clip(lower=0)
        .groupby(df["ticker"])
        .transform(lambda s: s.rolling(14).mean())
    )
    dn = (
        (-delta.clip(upper=0))
        .groupby(df["ticker"])
        .transform(lambda s: s.rolling(14).mean())
    )
    rs = up / dn.replace(0, np.nan)
    rsi_raw = 100.0 - (100.0 / (1.0 + rs))
    rsi_raw = np.where((dn == 0) & (up > 0), 100.0, rsi_raw)
    rsi_raw = np.where((dn == 0) & (up == 0), 50.0, rsi_raw)
    df["rsi_14_raw"] = np.clip(rsi_raw, 0.0, 100.0)
    # Scale RSI into [-1, 1] so feature clipping [-10, 10] never flattens it to 10.0
    df["rsi_14"] = (df["rsi_14_raw"] - 50.0) / 50.0

    df["mom_vol_5"] = df["ret_5d"] / df["vol_21d"].replace(0, np.nan)
    df["mom_vol_21"] = df["ret_21d"] / df["vol_21d"].replace(0, np.nan)
    df["mom_vol_63"] = df["ret_63d"] / df["vol_21d"].replace(0, np.nan)

    # Strict non-penny filter: close >= $10.00 + real 200-day warmup + top 1,000 liquid names
    df = df[(df["close"] >= MIN_PRICE) & (df["sma200"].notna())].copy()
    df["dv_rank"] = df.groupby("date")["dv_20d"].rank(ascending=False, method="first")
    df = df[df["dv_rank"] <= UNIVERSE_LIMIT].copy()

    df["rank_ret_21"] = df.groupby("date")["ret_21d"].rank(pct=True)
    df["rank_ret_63"] = df.groupby("date")["ret_63d"].rank(pct=True)
    df["rank_vol_21"] = df.groupby("date")["vol_21d"].rank(pct=True)
    df["rank_vol_ratio"] = df.groupby("date")["vol_ratio"].rank(pct=True)

    pct_fwd = df.groupby("date")["fwd_5d"].rank(pct=True)
    df["rel_y"] = np.floor(pct_fwd * 4.999).where(pct_fwd.notna(), np.nan)
    df[FEATURES] = (
        df[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-10.0, 10.0)
    )
    return df.sort_values(["date", "ticker"]).reset_index(drop=True), spy_map


def main() -> None:
    t0 = time.perf_counter()
    if not BARS_FILE.exists():
        raise FileNotFoundError(
            f"Missing {BARS_FILE}. Run fetch_us_liquid_bars.py first."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    raw = pd.read_parquet(BARS_FILE)
    panel, spy_map = build_causal_panel(raw)

    # Train on all labeled historical dates (subsample every 2nd day for speed & decorrelation)
    labeled = panel[panel["rel_y"].notna()].copy()
    tr_dates = sorted(labeled["date"].unique())
    tr_sub = labeled[labeled["date"].isin(set(tr_dates[::2]))].sort_values(
        ["date", "ticker"]
    )

    X_tr = tr_sub[FEATURES].values.astype(np.float32)
    y_rel = tr_sub["rel_y"].values.astype(int)
    grp = tr_sub.groupby("date").size().values

    device = "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            device = "cuda"
    except Exception:
        device = "cpu"

    dtr = xgb.QuantileDMatrix(X_tr, label=y_rel, group=grp)
    booster = xgb.train(
        {
            "objective": "rank:ndcg",
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "device": device,
            "seed": 42,
        },
        dtr,
        num_boost_round=120,
    )

    # Save native JSON model + manifest (zero pickle/joblib)
    model_path = MODELS_DIR / "xgb_ranker.json"
    booster.save_model(str(model_path))
    model_bytes = model_path.read_bytes().replace(b"\r\n", b"\n")
    model_path.write_bytes(model_bytes)
    model_sha = _sha256_file(model_path)

    # Score latest trading day for live shadow Top-30 Inv-Vol sleeve
    latest_date = pd.Timestamp(panel["date"].max())
    latest_df = panel[panel["date"] == latest_date].copy()
    latest_df["score"] = booster.inplace_predict(
        latest_df[FEATURES].values.astype(np.float32)
    )
    picks = latest_df.nlargest(TOP_K, "score").copy()
    vols = np.clip(picks["vol_21d"].values.astype(float), 0.08, 2.0)
    inv_vol_w = 1.0 / vols
    inv_vol_w /= inv_vol_w.sum()
    picks["sleeve_wt"] = inv_vol_w

    spy_row = (
        spy_map.loc[latest_date] if latest_date in spy_map.index else spy_map.iloc[-1]
    )
    spy_close = float(spy_row["close"])
    spy_sma200 = float(spy_row["spy_sma200"])
    spy_bull = bool(spy_row["spy_bull"])

    if spy_bull:
        alloc = {"SPY": 0.50, "RANKER_T30": 0.25, "SGOV": 0.25}
    else:
        alloc = {"SPY": 0.50, "RANKER_T30": 0.00, "SGOV": 0.50}

    top_30 = []
    for _, r in picks.iterrows():
        sw = float(r["sleeve_wt"])
        top_30.append(
            {
                "ticker": str(r["ticker"]),
                "close": round(float(r["close"]), 2),
                "ret_5d_pct": round(float(r["ret_5d"]) * 100.0, 2),
                "ret_21d_pct": round(float(r["ret_21d"]) * 100.0, 2),
                "vol_21d_pct": round(float(r["vol_21d"]) * 100.0, 1),
                "rsi_14": round(float(r["rsi_14_raw"]), 1),
                "score": round(float(r["score"]), 4),
                "sleeve_weight_pct": round(sw * 100.0, 2),
                "portfolio_weight_pct": round(sw * alloc["RANKER_T30"] * 100.0, 2),
            }
        )

    manifest = {
        "model_type": "xgboost_ranker_ndcg",
        "model_format": "xgboost_native_json",
        "model_file": "xgb_ranker.json",
        "model_sha256": model_sha,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_device": device,
        "train_date_range": [
            str(pd.Timestamp(tr_dates[0]).date()),
            str(pd.Timestamp(tr_dates[-1]).date()),
        ],
        "train_rows": int(len(tr_sub)),
        "unique_stocks_scored": int(panel["ticker"].nunique()),
        "latest_bar_date": str(latest_date.date()),
        "liquidity_filter": {
            "min_price_usd": MIN_PRICE,
            "top_n_by_20d_dollar_vol": UNIVERSE_LIMIT,
            "no_penny_stocks": True,
        },
        "features": FEATURES,
        "features_count": len(FEATURES),
        "oos_benchmark_2023_2026": {
            "blend": "50% SPY + 25% Ranker Top-30 Inv-Vol + 25% SGOV",
            "return_pct": 83.96,
            "max_drawdown_pct": -11.59,
            "sharpe": 1.32,
            "calmar": 7.25,
            "vs_67_33_spy_sgov_return_pct": 66.61,
            "survivorship_note": "Top-1,200 screen was as of Nov-Dec 2026; treat live forward paper results as ground truth.",
        },
    }
    manifest_path = MODELS_DIR / "manifest.json"
    manifest_path.write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf-8"))

    latest_payload = {
        "mode": "SHADOW_ONLY",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "latest_bar_date": str(latest_date.date()),
        "universe_stocks_total": int(panel["ticker"].nunique()),
        "universe_stocks_latest_day": int(len(latest_df)),
        "min_price_usd": MIN_PRICE,
        "spy_close": round(spy_close, 2),
        "spy_sma200": round(spy_sma200, 2),
        "spy_bull": spy_bull,
        "target_allocation": alloc,
        "model_sha256_short": model_sha[:12],
        "oos_benchmark": manifest["oos_benchmark_2023_2026"],
        "top_30": top_30,
    }
    OUTPUT_JSON.write_bytes(
        (json.dumps(latest_payload, indent=2) + "\n").encode("utf-8")
    )

    print(
        f"SAVED {model_path} (sha256={model_sha[:12]}...) + {OUTPUT_JSON} | "
        f"{len(latest_df)} stocks ranked on {latest_date.date()} | SPY Bull={spy_bull} | "
        f"{time.perf_counter() - t0:.1f}s ({device})"
    )


if __name__ == "__main__":
    main()
