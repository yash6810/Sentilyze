import math
import pandas as pd
import numpy as np


def create_technical_indicators(price_history: pd.DataFrame) -> pd.DataFrame:
    """
    Create technical indicators from price history.

    Args:
        price_history (pd.DataFrame): A DataFrame containing historical price data.

    Returns:
        pd.DataFrame: The input DataFrame with added technical indicator columns.
    """
    # SHIFT price data to prevent lookahead bias.
    ph_shifted = price_history.shift(1)

    # Moving averages including 200-day for regime filter
    price_history["ma7"] = ph_shifted["Close"].rolling(window=7).mean()
    price_history["ma21"] = ph_shifted["Close"].rolling(window=21).mean()
    price_history["sma200"] = ph_shifted["Close"].rolling(window=200).mean()

    # Relative Strength Index (RSI)
    delta = ph_shifted["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / (loss + 1e-10)  # Add epsilon to prevent division by zero
    price_history["rsi"] = 100 - (100 / (1 + rs))

    # MACD
    exp12 = ph_shifted["Close"].ewm(span=12, adjust=False).mean()
    exp26 = ph_shifted["Close"].ewm(span=26, adjust=False).mean()
    price_history["macd"] = exp12 - exp26

    # Bollinger Bands
    price_history["bollinger_upper"] = (
        price_history["ma21"] + 2 * ph_shifted["Close"].rolling(window=21).std()
    )
    price_history["bollinger_lower"] = (
        price_history["ma21"] - 2 * ph_shifted["Close"].rolling(window=21).std()
    )

    # Stochastic Oscillator
    low14 = ph_shifted["Low"].rolling(window=14).min()
    high14 = ph_shifted["High"].rolling(window=14).max()
    price_history["stochastic_oscillator"] = 100 * (
        (ph_shifted["Close"] - low14) / (high14 - low14 + 1e-10)
    )

    # Average True Range (ATR)
    high_low = ph_shifted["High"] - ph_shifted["Low"]
    high_close = (ph_shifted["High"] - price_history["Close"].shift(2)).abs()
    low_close = (ph_shifted["Low"] - price_history["Close"].shift(2)).abs()
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    price_history["atr"] = true_range.rolling(14).mean()

    # Short and medium-term price momentum (zero-lookahead since using ph_shifted)
    price_history["return_1d"] = ph_shifted["Close"].pct_change(1)
    price_history["return_5d"] = ph_shifted["Close"].pct_change(5)
    price_history["return_21d"] = ph_shifted["Close"].pct_change(21)
    price_history["volatility_21d"] = (
        ph_shifted["Close"].pct_change(1).rolling(21).std()
    )
    price_history["price_to_sma200"] = ph_shifted["Close"] / (
        price_history["sma200"] + 1e-10
    )
    price_history["rsi_slope"] = price_history["rsi"].diff(3)

    # Enhanced momentum, volume, and volatility ratio features
    price_history["ma_spread"] = (
        (
            (price_history["ma7"] - price_history["ma21"])
            / (price_history["ma21"] + 1e-5)
        )
        .replace([float("inf"), float("-inf")], 0.0)
        .fillna(0.0)
    )

    if "Volume" in ph_shifted.columns:
        price_history["volume_ratio"] = (
            (ph_shifted["Volume"] / (ph_shifted["Volume"].rolling(20).mean() + 1e-5))
            .replace([float("inf"), float("-inf")], 1.0)
            .fillna(1.0)
        )
    else:
        price_history["volume_ratio"] = 1.0

    price_history["atr_ratio"] = (
        (price_history["atr"] / (ph_shifted["Close"] + 1e-5))
        .replace([float("inf"), float("-inf")], 0.0)
        .fillna(0.0)
    )

    # =========================================================================
    # High-Order Formulaic Alpha Factors (Qlib-Inspired Microstructure Signals)
    # =========================================================================
    # 1. 20-Day Rolling Return Skewness (Asymmetry of price innovations)
    ret_1d = ph_shifted["Close"].pct_change(1)
    price_history["alpha_vol_skew_20d"] = (
        ret_1d.rolling(20)
        .skew()
        .replace([float("inf"), float("-inf")], 0.0)
        .fillna(0.0)
    )

    # 2. Intraday Range Expansion Volatility Ratio (vs 50-day baseline)
    atr_50 = true_range.rolling(50).mean() + 1e-5
    price_history["alpha_range_vol_ratio"] = (
        (true_range / atr_50).replace([float("inf"), float("-inf")], 1.0).fillna(1.0)
    )

    # 3. 5-Day Acceleration of Chaikin Money Flow (CMF derivative)
    if "Volume" in ph_shifted.columns:
        cl_spread = (ph_shifted["Close"] - ph_shifted["Low"]) - (
            ph_shifted["High"] - ph_shifted["Close"]
        )
        hl_diff = ph_shifted["High"] - ph_shifted["Low"] + 1e-5
        mf_multiplier = cl_spread / hl_diff
        mf_volume = mf_multiplier * ph_shifted["Volume"]
        cmf_20 = mf_volume.rolling(20).sum() / (
            ph_shifted["Volume"].rolling(20).sum() + 1e-5
        )
        price_history["alpha_money_flow_accel"] = (
            cmf_20.diff(5).replace([float("inf"), float("-inf")], 0.0).fillna(0.0)
        )
    else:
        price_history["alpha_money_flow_accel"] = 0.0

    # 4. Normalized Trend Residuals (Z-score of price vs 21-day EWMA)
    ewma21 = ph_shifted["Close"].ewm(span=21, adjust=False).mean()
    roll_std21 = ph_shifted["Close"].rolling(21).std() + 1e-5
    price_history["alpha_trend_residual"] = (
        ((ph_shifted["Close"] - ewma21) / roll_std21)
        .replace([float("inf"), float("-inf")], 0.0)
        .fillna(0.0)
    )

    # 5. Fixed-Width Window Fractional Differentiation (Preserves 90%+ Long Memory while ADF Stationary)
    from src.fractional_diff import fractional_differentiation_ffd

    try:
        ffd_close = fractional_differentiation_ffd(ph_shifted["Close"], d=0.40)
        price_history["Close_FFD"] = ffd_close
    except Exception:
        price_history["Close_FFD"] = ph_shifted["Close"].diff()
    price_history["Close_FFD"] = (
        price_history["Close_FFD"]
        .ffill()
        .replace([float("inf"), float("-inf")], 0.0)
        .fillna(0.0)
    )

    # 6. Microstructure VPVR Point of Control (PoC) & Value Area
    try:
        from src.orderflow_chart import calculate_volume_profile

        _, poc_p, vah_p, val_p = calculate_volume_profile(ph_shifted)
        if poc_p > 0:
            price_history["poc_distance_pct"] = (
                ((ph_shifted["Close"] - poc_p) / (poc_p + 1e-5))
                .replace([float("inf"), float("-inf")], 0.0)
                .fillna(0.0)
            )
            price_history["is_above_poc"] = (ph_shifted["Close"] > poc_p).astype(float)
            price_history["in_value_area"] = (
                (ph_shifted["Close"] >= val_p) & (ph_shifted["Close"] <= vah_p)
            ).astype(float)
        else:
            price_history["poc_distance_pct"] = 0.0
            price_history["is_above_poc"] = 0.5
            price_history["in_value_area"] = 0.5
    except Exception:
        price_history["poc_distance_pct"] = 0.0
        price_history["is_above_poc"] = 0.5
        price_history["in_value_area"] = 0.5

    # 7. Volume-Synchronized Probability of Toxicity (VPIN Proxy)
    try:
        from scipy import stats

        ret_series = ph_shifted["Close"].pct_change()
        sigma_ret = ret_series.rolling(20).std().fillna(1e-4)
        z_ret = (ret_series / (sigma_ret + 1e-6)).clip(-3.0, 3.0)
        buy_share = pd.Series(stats.norm.cdf(z_ret.values), index=ph_shifted.index)
        vpin_raw = (buy_share - 0.5).abs() * 2.0
        price_history["vpin_proxy"] = (
            vpin_raw.rolling(10)
            .mean()
            .replace([float("inf"), float("-inf")], 0.35)
            .fillna(0.35)
        )
    except Exception:
        price_history["vpin_proxy"] = 0.35

    # 8. Rolling Volume-Weighted Average Price (VWAP) & Dynamic Volatility Bands (Pillar B / Market Microstructure)
    if (
        "Volume" in ph_shifted.columns
        and "High" in ph_shifted.columns
        and "Low" in ph_shifted.columns
    ):
        typical_price = (
            ph_shifted["High"] + ph_shifted["Low"] + ph_shifted["Close"]
        ) / 3.0
        pv = typical_price * ph_shifted["Volume"]
        cum_pv_20 = pv.rolling(window=20).sum()
        cum_vol_20 = ph_shifted["Volume"].rolling(window=20).sum() + 1e-5
        vwap_20 = cum_pv_20 / cum_vol_20
        price_history["vwap_20"] = vwap_20

        # Distance to VWAP stretch ratio (percentage deviation from volume-weighted fair value)
        price_history["vwap_distance_pct"] = (
            ((ph_shifted["Close"] - vwap_20) / (vwap_20 + 1e-5))
            .replace([float("inf"), float("-inf")], 0.0)
            .fillna(0.0)
        )
        # Dynamic VWAP standard deviation bands (institutional bounce and exhaustion channels)
        dev_sq = ph_shifted["Volume"] * ((typical_price - vwap_20) ** 2)
        vwap_std_20 = np.sqrt(dev_sq.rolling(window=20).sum() / cum_vol_20)
        price_history["vwap_upper_band"] = vwap_20 + 2.0 * vwap_std_20
        price_history["vwap_lower_band"] = vwap_20 - 2.0 * vwap_std_20
        price_history["is_above_vwap"] = (ph_shifted["Close"] > vwap_20).astype(float)
    else:
        price_history["vwap_20"] = price_history["ma21"]
        price_history["vwap_distance_pct"] = 0.0
        price_history["vwap_upper_band"] = price_history["bollinger_upper"]
        price_history["vwap_lower_band"] = price_history["bollinger_lower"]
        price_history["is_above_vwap"] = 0.5

    return price_history


def aggregate_sentiment_scores(news_with_sentiment: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate sentiment scores per day using Swift-Weighted FinBERT authority scores,
    recency decay, and computing dispersion, shock Z-scores, and catalyst intensity.

    Args:
        news_with_sentiment (pd.DataFrame): A DataFrame containing news data with a DatetimeIndex.

    Returns:
        pd.DataFrame: A DataFrame with aggregated daily sentiment scores.
    """
    if news_with_sentiment.empty:
        return pd.DataFrame(
            columns=[
                "mean_sentiment_score",
                "positive",
                "negative",
                "neutral",
                "sentiment_dispersion",
                "sentiment_shock_z",
                "asymmetric_negative_shock",
                "catalyst_intensity",
            ]
        )

    df_sent = news_with_sentiment.copy()

    # Ensure DatetimeIndex for daily resampling
    if not isinstance(df_sent.index, pd.DatetimeIndex):
        date_col = next(
            (
                c
                for c in ["publishedAt", "Date", "date", "timestamp"]
                if c in df_sent.columns
            ),
            None,
        )
        if date_col:
            df_sent[date_col] = pd.to_datetime(
                df_sent[date_col], utc=True, format="mixed"
            )
            df_sent = df_sent.set_index(date_col)
        else:
            df_sent.index = pd.to_datetime(df_sent.index, utc=True, format="mixed")

    # Check if effective_weight exists; if not, assign equal weight
    if "effective_weight" not in df_sent.columns:
        df_sent["effective_weight"] = 1.0

    df_sent["weighted_prod"] = df_sent["sentiment_score"] * df_sent["effective_weight"]

    # Daily resampled aggregation
    daily_agg = df_sent.resample("D").agg(
        total_weighted_prod=("weighted_prod", "sum"),
        total_weight=("effective_weight", "sum"),
        raw_mean=("sentiment_score", "mean"),
        sentiment_dispersion=("sentiment_score", "std"),
    )

    daily_sentiment = pd.DataFrame(index=daily_agg.index)
    weights_sum = daily_agg["total_weight"]
    daily_sentiment["mean_sentiment_score"] = np.where(
        weights_sum > 0,
        daily_agg["total_weighted_prod"] / weights_sum,
        daily_agg["raw_mean"],
    )
    daily_sentiment["mean_sentiment_score"] = daily_sentiment[
        "mean_sentiment_score"
    ].fillna(0.0)
    daily_sentiment["sentiment_dispersion"] = daily_agg["sentiment_dispersion"].fillna(
        0.0
    )

    # Catalyst Intensity: count of Tier 1 catalysts (source_weight >= 2.5) per day
    if "source_weight" in df_sent.columns:
        df_sent["is_tier1"] = (df_sent["source_weight"] >= 2.5).astype(float)
        daily_sentiment["catalyst_intensity"] = (
            df_sent["is_tier1"].resample("D").sum().fillna(0.0)
        )
    else:
        daily_sentiment["catalyst_intensity"] = 0.0

    # Sentiment Shock Z-Score vs 5-day baseline
    s_roll_mean = (
        daily_sentiment["mean_sentiment_score"].rolling(5, min_periods=1).mean()
    )
    s_roll_std = (
        daily_sentiment["mean_sentiment_score"]
        .rolling(5, min_periods=1)
        .std()
        .fillna(0.0)
    )
    daily_sentiment["sentiment_shock_z"] = (
        ((daily_sentiment["mean_sentiment_score"] - s_roll_mean) / (s_roll_std + 1e-4))
        .replace([float("inf"), float("-inf")], 0.0)
        .fillna(0.0)
    )

    # Asymmetric Negative Shock: (negative sentiment squared)
    daily_sentiment["asymmetric_negative_shock"] = (
        daily_sentiment["mean_sentiment_score"].clip(upper=0.0) ** 2
    )

    daily_sentiment.index = daily_sentiment.index.normalize()

    # Convert sentiment labels to lowercase before creating dummies
    df_sent["sentiment_label"] = df_sent["sentiment_label"].astype(str).str.lower()

    # Count sentiment labels per day
    sentiment_counts = pd.get_dummies(df_sent["sentiment_label"]).resample("D").sum()
    daily_sentiment = pd.concat([daily_sentiment, sentiment_counts], axis=1)

    # Ensure all expected sentiment columns exist
    for col in ["positive", "negative", "neutral"]:
        if col not in daily_sentiment.columns:
            daily_sentiment[col] = 0

    # Fill NaN values that result from resampling empty days
    daily_sentiment = daily_sentiment.fillna(0)

    return daily_sentiment


def apply_exponential_sentiment_decay(
    series: pd.Series,
    half_life_sessions: float = 3.0,
) -> pd.Series:
    """
    Applies point-in-time causal exponential decay to sentiment series across missing trading sessions.

    When a session has no new news headline (represented by NaN), sentiment decays toward zero with a
    half-life of `half_life_sessions` trading sessions:
        S_t = S_{t-1} * exp(-lambda * delta_sessions)
    where lambda = ln(2) / half_life_sessions.

    Args:
        series (pd.Series): A time series of sentiment values with NaNs on days without fresh headlines.
        half_life_sessions (float): Half-life in trading sessions (default: 3.0 sessions).

    Returns:
        pd.Series: Decayed sentiment series without forward-fill distortion.
    """
    if series.empty:
        return series

    decay_factor = math.exp(-math.log(2.0) / max(0.1, float(half_life_sessions)))
    vals = series.to_numpy(dtype=float, copy=True)
    current_val = 0.0
    out = np.zeros_like(vals)

    for i in range(len(vals)):
        v = vals[i]
        if not np.isnan(v):
            current_val = float(v)
        else:
            current_val = current_val * decay_factor
            if abs(current_val) <= 1e-4:
                current_val = 0.0
        out[i] = current_val

    return pd.Series(out, index=series.index, name=series.name)


def create_features(
    price_history_with_indicators: pd.DataFrame,
    daily_sentiment: pd.DataFrame,
    vix_data: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Merges price history with daily sentiment scores and VIX data to create a feature set.

    Args:
        price_history_with_indicators (pd.DataFrame): A DataFrame containing price history with technical indicators.
        daily_sentiment (pd.DataFrame): A DataFrame containing aggregated daily sentiment scores.
        vix_data (pd.DataFrame, optional): A DataFrame containing VIX history.

    Returns:
        pd.DataFrame: A merged DataFrame containing the complete feature set.
    """
    # Normalize indices to ensure clean alignment on midnight UTC
    price_history_with_indicators.index = (
        price_history_with_indicators.index.normalize()
    )
    daily_sentiment.index = daily_sentiment.index.normalize()

    # SHIFT sentiment data to prevent lookahead bias (use yesterday's news for today's prediction)
    daily_sentiment = daily_sentiment.shift(1)

    merged_df = pd.merge(
        price_history_with_indicators,
        daily_sentiment,
        left_index=True,
        right_index=True,
        how="left",
    )

    # Merge VIX if provided
    if vix_data is not None and not vix_data.empty:
        # Keep only the Close column from VIX and rename it
        vix_subset = vix_data[["Close"]].rename(columns={"Close": "vix_close"})
        # Calculate 5-day moving average of VIX
        vix_subset["vix_ma5"] = vix_subset["vix_close"].rolling(window=5).mean()
        vix_subset["vix_change_1d"] = vix_subset["vix_close"].pct_change(1)
        vix_subset = vix_subset.shift(1)

        merged_df = pd.merge(
            merged_df, vix_subset, left_index=True, right_index=True, how="left"
        )
    else:
        # If no VIX data, fill with 0 (or some default) just to keep columns present
        merged_df["vix_close"] = 0
        merged_df["vix_ma5"] = 0
        merged_df["vix_change_1d"] = 0

    sentiment_continuous_cols = [
        "mean_sentiment_score",
        "sentiment_shock_z",
        "asymmetric_negative_shock",
        "catalyst_intensity",
    ]
    sentiment_discrete_cols = [
        "positive",
        "negative",
        "neutral",
        "sentiment_dispersion",
    ]

    # Apply causal exponential decay to continuous sentiment metrics
    for col in sentiment_continuous_cols:
        if col in merged_df.columns:
            merged_df[col] = apply_exponential_sentiment_decay(
                merged_df[col], half_life_sessions=3.0
            )

    # Discrete headline counts and dispersion reset to 0 on days without news
    for col in sentiment_discrete_cols:
        if col in merged_df.columns:
            merged_df[col] = merged_df[col].fillna(0.0)

    # Forward fill technical indicators and macro volatility
    non_sentiment_cols = [
        c
        for c in merged_df.columns
        if c not in sentiment_continuous_cols and c not in sentiment_discrete_cols
    ]
    merged_df[non_sentiment_cols] = merged_df[non_sentiment_cols].ffill()
    merged_df.replace([float("inf"), float("-inf")], 0.0, inplace=True)
    merged_df.fillna(0.0, inplace=True)

    # Create the target variable: 1 if next day's close is higher, 0 otherwise
    merged_df["target"] = (merged_df["Close"].shift(-1) > merged_df["Close"]).astype(
        int
    )

    # Drop raw price data to prevent leakage
    cols_to_drop = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "Dividends",
        "Stock Splits",
    ]
    merged_df = merged_df.drop(columns=cols_to_drop, errors="ignore")

    return merged_df
