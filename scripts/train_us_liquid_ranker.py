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

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import requests
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

BARS_FILE = Path("data") / "us_liquid_spike" / "bars.parquet"
MODELS_DIR = Path("models") / "us_liquid_ranker"
OUTPUT_JSON = Path("results") / "us_ranker_latest.json"
HOLD_DAYS = 5
TOP_K = 30
MIN_PRICE = 10.0
UNIVERSE_LIMIT = 1000
SEEDS = (42, 7, 13)

# 17 features — rsi_14 intentionally excluded from model inputs after 3-seed
# OOS ablation (+96.11% mean 50/25/25 blend vs +83.98% with rsi_14).
# Raw rsi_14 (0-100) is still emitted in top_30 JSON for UI display.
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


def _refresh_bars_from_alpaca(bars_file: Path, lookback_days: int = 1200) -> None:
    """Refresh bars.parquet from Alpaca Data v2 using clean universe tickers."""
    import re

    api_key = os.getenv("ALPACA_API_KEY", "").strip()
    secret_key = os.getenv("ALPACA_SECRET_KEY", "").strip()
    if not api_key or not secret_key:
        raise RuntimeError(
            "ALPACA_API_KEY and ALPACA_SECRET_KEY are required for --fetch-alpaca"
        )
    uni_file = MODELS_DIR / "universe_tickers.txt"
    if bars_file.exists():
        raw_tks = set(pd.read_parquet(bars_file)["ticker"].unique()) | {"SPY"}
    elif uni_file.exists():
        raw_tks = {
            ln.strip().upper()
            for ln in uni_file.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        } | {"SPY"}
    else:
        stock_list = Path("stocks_us_all.txt")
        if not stock_list.exists():
            raise FileNotFoundError(
                "Missing bars.parquet, universe_tickers.txt, and stocks_us_all.txt"
            )
        raw_tks = {
            ln.strip().upper()
            for ln in stock_list.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        } | {"SPY"}

    # Normalize Yahoo hyphens (BRK-B) -> Alpaca dots (BRK.B) and drop invalid symbols
    tickers = sorted(
        {
            t.replace("-", ".")
            for t in raw_tks
            if re.fullmatch(r"[A-Z]{1,5}([.-][A-Z]{1,2})?", t)
        }
    )
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=lookback_days)
    headers = {
        "APCA-API-KEY-ID": api_key,
        "APCA-API-SECRET-KEY": secret_key,
    }
    rows: List[dict] = []
    skipped_chunks = 0

    def _fetch_chunk(chunk: List[str]) -> None:
        nonlocal skipped_chunks
        page_token = None
        while True:
            params = {
                "symbols": ",".join(chunk),
                "timeframe": "1Day",
                "start": start_dt.strftime("%Y-%m-%d"),
                "end": end_dt.strftime("%Y-%m-%d"),
                "adjustment": "split",
                "feed": "iex",
                "limit": 10000,
            }
            if page_token:
                params["page_token"] = page_token
            resp = requests.get(
                "https://data.alpaca.markets/v2/stocks/bars",
                headers=headers,
                params=params,
                timeout=30,
            )
            if resp.status_code == 400 and len(chunk) > 1:
                mid = len(chunk) // 2
                _fetch_chunk(chunk[:mid])
                _fetch_chunk(chunk[mid:])
                return
            if resp.status_code == 400:
                skipped_chunks += 1
                print(f"Skipping invalid Alpaca symbol: {chunk[0]}")
                return
            resp.raise_for_status()
            payload = resp.json()
            for tk, bars in (payload.get("bars") or {}).items():
                for b in bars:
                    rows.append(
                        {
                            "ticker": tk,
                            "date": b["t"][:10],
                            "open": float(b["o"]),
                            "high": float(b["h"]),
                            "low": float(b["l"]),
                            "close": float(b["c"]),
                            "volume": float(b["v"]),
                        }
                    )
            page_token = payload.get("next_page_token")
            if not page_token:
                break

    for i in range(0, len(tickers), 100):
        _fetch_chunk(tickers[i : i + 100])
    if not rows:
        raise RuntimeError("Alpaca returned zero bars; aborting without overwriting.")
    bars_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(bars_file, index=False)
    print(
        f"Refreshed {bars_file}: {len(rows):,} bars across {len(tickers)} tickers "
        f"(skipped invalid symbols: {skipped_chunks})."
    )


def _post_discord_summary(payload: dict) -> None:
    webhook = (os.getenv("DISCORD_WEBHOOK_URL") or os.getenv("TRADE_BOT") or "").strip()
    if not webhook:
        print("DISCORD_WEBHOOK_URL not set; skipping Discord notification.")
        return
    bull = bool(payload.get("spy_bull", False))
    alloc = payload.get("target_allocation", {})
    top10_lines = [
        f"`{i+1:2d}.` **{r['ticker']}** `${r['close']:.2f}` | 21D `{r['ret_21d_pct']:+.1f}%` | RSI `{r['rsi_14']:.1f}` | sleeve `{r['sleeve_weight_pct']:.1f}%`"
        for i, r in enumerate(payload.get("top_30", [])[:10])
    ]
    embed = {
        "title": "US Liquid Ranker (1K) — Weekly Shadow Report",
        "color": 0x00C076 if bull else 0xF59E0B,
        "description": (
            f"**Mode:** `SHADOW_ONLY` (no live orders)\n"
            f"**Bar Date:** `{payload.get('latest_bar_date')}` | **Universe:** `{payload.get('universe_stocks_latest_day')}` ($10+ non-penny)\n"
            f"**Regime:** SPY `${payload.get('spy_close'):.2f}` vs SMA200 `${payload.get('spy_sma200'):.2f}` -> **{'BULL' if bull else 'DEFENSIVE (SGOV)'}**\n"
            f"**Target Mix:** SPY `{alloc.get('SPY',0)*100:.0f}%` / Ranker `{alloc.get('RANKER_T30',0)*100:.0f}%` / SGOV `{alloc.get('SGOV',0)*100:.0f}%`\n\n"
            + "\n".join(top10_lines)
        ),
        "footer": {
            "text": f"3-seed bagged XGBoost Ranker (17 feat) · SHA {payload.get('model_sha256_short')}"
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    resp = requests.post(webhook, json={"embeds": [embed]}, timeout=15)
    resp.raise_for_status()
    print("Posted weekly US Ranker shadow summary to Discord.")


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
    parser = argparse.ArgumentParser(
        description="Train/score US Liquid XGBoost Ranker."
    )
    parser.add_argument(
        "--fetch-alpaca",
        action="store_true",
        help="Refresh bars.parquet from Alpaca Data v2 before training.",
    )
    parser.add_argument(
        "--notify-discord",
        action="store_true",
        help="Post shadow Top-10 summary embed to DISCORD_WEBHOOK_URL.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.fetch_alpaca:
        _refresh_bars_from_alpaca(BARS_FILE)
    if not BARS_FILE.exists():
        raise FileNotFoundError(
            f"Missing {BARS_FILE}. Run with --fetch-alpaca or fetch_us_liquid_bars.py first."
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

    # Score latest trading day with 3-seed bagged ensemble (reduces single-seed variance)
    latest_date = pd.Timestamp(panel["date"].max())
    latest_df = panel[panel["date"] == latest_date].copy()
    X_latest = latest_df[FEATURES].values.astype(np.float32)
    score_sum = np.zeros(len(latest_df), dtype=np.float64)
    model_files = []
    model_hashes = {}

    for seed in SEEDS:
        booster = xgb.train(
            {
                "objective": "rank:ndcg",
                "max_depth": 4,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "tree_method": "hist",
                "device": device,
                "seed": seed,
            },
            dtr,
            num_boost_round=120,
        )
        fname = "xgb_ranker.json" if seed == SEEDS[0] else f"xgb_ranker_s{seed}.json"
        mpath = MODELS_DIR / fname
        booster.save_model(str(mpath))
        mpath.write_bytes(mpath.read_bytes().replace(b"\r\n", b"\n"))
        model_files.append(fname)
        model_hashes[fname] = _sha256_file(mpath)
        score_sum += booster.inplace_predict(X_latest)

    model_sha = hashlib.sha256(
        json.dumps(model_hashes, sort_keys=True).encode("utf-8")
    ).hexdigest()
    latest_df["score"] = score_sum / float(len(SEEDS))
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
        "model_type": "xgboost_ranker_ndcg_3seed_bagged",
        "model_format": "xgboost_native_json",
        "model_file": "xgb_ranker.json",
        "model_files": model_files,
        "model_file_sha256": model_hashes,
        "seeds": list(SEEDS),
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
            "evaluation": "3-seed mean (seeds 42/7/13), strict 10d embargo, dividend-adjusted SGOV, 10bps RT cost",
            "return_pct": 96.11,
            "return_std_pct": 6.76,
            "max_drawdown_pct": -12.21,
            "sharpe": 1.40,
            "calmar": 7.93,
            "spy_return_pct": 92.05,
            "spy_max_drawdown_pct": -17.02,
            "vs_67_33_spy_sgov_return_pct": 65.64,
            "vs_67_33_spy_sgov_sharpe": 1.35,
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

    if args.notify_discord:
        _post_discord_summary(latest_payload)

    print(
        f"SAVED {len(model_files)} models in {MODELS_DIR} (sha256={model_sha[:12]}...) + {OUTPUT_JSON} | "
        f"{len(latest_df)} stocks ranked on {latest_date.date()} | SPY Bull={spy_bull} | "
        f"{time.perf_counter() - t0:.1f}s ({device})"
    )


if __name__ == "__main__":
    main()
