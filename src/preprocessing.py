import pandas as pd
import yfinance as yf
import os
import time
from src.utils import get_logger, sanitize_filename, safe_path_join
from src.data_ingestion import get_price_history, get_news, get_vix_data
from src.sentiment_analysis import get_sentiment
from src.feature_engineering import (
    create_technical_indicators,
    aggregate_sentiment_scores,
    create_features,
)
from typing import Any
import threading

logger = get_logger(__name__)

_ANALYZER_LOCK = threading.Lock()
_SENTIMENT_ANALYZER_INSTANCE = None


def __getattr__(name: str):
    """Lazy-loads heavy transformers components on-demand to protect Streamlit memory."""
    if name in ("AutoTokenizer", "AutoModelForSequenceClassification", "pipeline"):
        import transformers

        attr = getattr(transformers, name)
        globals()[name] = attr
        return attr
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def _load_sentiment_analyzer() -> Any:
    """
    Thread-safely loads the FinBERT sentiment analysis model and tokenizer once
    into memory as a shared singleton, preventing multi-threaded reloading races.
    """
    global _SENTIMENT_ANALYZER_INSTANCE
    if _SENTIMENT_ANALYZER_INSTANCE is not None:
        return _SENTIMENT_ANALYZER_INSTANCE

    with _ANALYZER_LOCK:
        if _SENTIMENT_ANALYZER_INSTANCE is not None:
            return _SENTIMENT_ANALYZER_INSTANCE

        import sys
        import torch
        from transformers import (
            AutoTokenizer as _DefaultTok,
            AutoModelForSequenceClassification as _DefaultModel,
            pipeline as _DefaultPipe,
        )

        mod = sys.modules.get(__name__)
        tok_cls = getattr(mod, "AutoTokenizer", _DefaultTok)
        model_cls = getattr(mod, "AutoModelForSequenceClassification", _DefaultModel)
        pipe_fn = getattr(mod, "pipeline", _DefaultPipe)

        try:
            torch.set_num_threads(2)
        except Exception:
            pass

        device = 0 if torch.cuda.is_available() else -1
        logger.info(
            f"Loading FinBERT sentiment analysis model for preprocessing (device={device})..."
        )
        local_path = "./models/finbert-fine-tuned"
        try:
            if os.path.exists(local_path):
                tokenizer = tok_cls.from_pretrained(
                    local_path, local_files_only=True
                )  # nosec B615
                model = model_cls.from_pretrained(
                    local_path, local_files_only=True
                )  # nosec B615
                if device == -1:
                    try:
                        import torch.quantization

                        model = torch.quantization.quantize_dynamic(
                            model, {torch.nn.Linear}, dtype=torch.qint8
                        )
                        logger.info(
                            "⚡ PyTorch INT8 Dynamic Quantization enabled for FinBERT on CPU."
                        )
                    except Exception as q_err:
                        logger.debug(f"INT8 quantization skipped: {q_err}")
                pipe_kwargs = {
                    "task": "sentiment-analysis",
                    "model": model,
                    "tokenizer": tokenizer,
                    "top_k": None,
                    "truncation": True,
                    "max_length": 512,
                }
                if (
                    device is not None
                    and device >= 0
                    and getattr(model, "hf_device_map", None) is None
                ):
                    pipe_kwargs["device"] = device
                _SENTIMENT_ANALYZER_INSTANCE = pipe_fn(**pipe_kwargs)
                return _SENTIMENT_ANALYZER_INSTANCE
        except Exception as e:
            logger.warning(
                f"Could not load local fine-tuned model at {local_path}: {e}. Falling back to ProsusAI/finbert..."
            )

        tokenizer = tok_cls.from_pretrained(
            "ProsusAI/finbert", revision="main", use_fast=True
        )  # nosec B615
        model = model_cls.from_pretrained(
            "ProsusAI/finbert", revision="main"
        )  # nosec B615
        if device == -1:
            try:
                import torch.quantization

                model = torch.quantization.quantize_dynamic(
                    model, {torch.nn.Linear}, dtype=torch.qint8
                )
                logger.info(
                    "⚡ PyTorch INT8 Dynamic Quantization enabled for FinBERT on CPU."
                )
            except Exception as q_err:
                logger.debug(f"INT8 quantization skipped: {q_err}")
        pipe_kwargs = {
            "task": "sentiment-analysis",
            "model": model,
            "tokenizer": tokenizer,
            "top_k": None,
            "truncation": True,
            "max_length": 512,
        }
        if (
            device is not None
            and device >= 0
            and getattr(model, "hf_device_map", None) is None
        ):
            pipe_kwargs["device"] = device
        _SENTIMENT_ANALYZER_INSTANCE = pipe_fn(**pipe_kwargs)
        return _SENTIMENT_ANALYZER_INSTANCE


def clean_headline_data(
    input_path: str, output_path: str, cache_dir: str = "data/processed"
):
    """
    Cleans a headline CSV file by removing rows with invalid stock tickers.
    Caches the list of valid and invalid tickers to speed up subsequent runs.

    Args:
        input_path (str): The path to the input CSV file.
        output_path (str): The path to save the cleaned CSV file.
        cache_dir (str): The directory to store ticker validation cache files.
    """
    logger.info(f"Reading data from {input_path}...")
    df = pd.read_csv(input_path, encoding="ISO-8859-1")

    if "headline" in df.columns:
        df.rename(
            columns={"date": "Date", "headline": "Title", "stock": "Ticker"},
            inplace=True,
        )

    original_rows = len(df)
    unique_tickers = df["Ticker"].unique()

    # --- Ticker Validation Caching ---
    os.makedirs(cache_dir, exist_ok=True)
    valid_tickers_cache_path = os.path.join(cache_dir, "valid_tickers.json")

    if os.path.exists(valid_tickers_cache_path):
        logger.info(f"Loading valid tickers from cache: {valid_tickers_cache_path}")
        with open(valid_tickers_cache_path, "r") as f:
            import json

            valid_tickers = json.load(f)
    else:
        from tqdm import tqdm

        logger.info("No valid tickers cache found. Validating all tickers...")
        valid_tickers = []
        invalid_tickers = []

        for ticker in tqdm(unique_tickers, desc="Validating tickers"):
            is_valid = False
            for attempt in range(3):
                try:
                    stock = yf.Ticker(ticker)
                    if not stock.history(period="1d").empty:
                        is_valid = True
                        break
                except Exception as e:
                    logger.warning(
                        f"Error validating {ticker} on attempt {attempt + 1}: {e}"
                    )
                    time.sleep(2)  # Wait before retrying

            if is_valid:
                valid_tickers.append(ticker)
            else:
                invalid_tickers.append(ticker)

        logger.info(
            f"Found {len(valid_tickers)} valid tickers and {len(invalid_tickers)} invalid tickers."
        )
        if invalid_tickers:
            logger.info(f"Invalid tickers found: {invalid_tickers[:20]}...")

        # Cache the results
        with open(valid_tickers_cache_path, "w") as f:
            import json

            json.dump(valid_tickers, f)
        logger.info(f"Saved valid tickers to cache: {valid_tickers_cache_path}")

    # Filter the DataFrame
    cleaned_df = df[df["Ticker"].isin(valid_tickers)]
    cleaned_rows = len(cleaned_df)

    logger.info(f"Removed {original_rows - cleaned_rows} rows with invalid tickers.")

    logger.info(f"Saving cleaned data to {output_path}...")
    cleaned_df.to_csv(output_path, index=False)
    logger.info("Done.")


def _get_api_key() -> str | None:
    """Safely attempts to retrieve the API key from Streamlit secrets, falling back to environment variables."""
    try:
        import streamlit as st

        try:
            if "NEWS_API_KEY" in st.secrets:
                return st.secrets["NEWS_API_KEY"]
        except Exception as e:
            logger.debug(f"Could not read NEWS_API_KEY from st.secrets: {e}")
    except ImportError:
        logger.debug("Streamlit not installed or not in active session")
    return os.environ.get("NEWS_API_KEY")


def preprocess_data(
    ticker: str, period: str = "10y", use_cache: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Orchestrates the data acquisition, sentiment analysis, and feature engineering
    for a given ticker.

    Args:
        ticker (str): The stock ticker to preprocess data for.
        period (str): The time period for the data (e.g., "10y", "5y", "max").
        use_cache (bool): If True, aggressively favors cached data (1 year duration).

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: A tuple containing:
            - features_df: A DataFrame with engineered features ready for model training.
            - price_history_with_indicators: The price history with technical indicators.
            - news_with_sentiment_df: The news headlines with sentiment scores.
    """
    logger.info(f"Starting data preprocessing for {ticker} (Use Cache: {use_cache})...")

    # 1. Fetch data sequentially to avoid yfinance rate limits
    logger.info("Fetching data...")
    api_key = _get_api_key()

    # Use 1 year cache duration if use_cache is True
    cache_duration = 8760 if use_cache else 24

    news_df = get_news(ticker, api_key, cache_duration_hours=cache_duration)
    price_history_df = get_price_history(
        ticker, period, cache_duration_hours=cache_duration
    )
    vix_df = get_vix_data(period, cache_duration_hours=cache_duration)

    # 2. Analyze sentiment
    logger.info("Analyzing sentiment...")
    # Check if cached sentiment exists to skip expensive FinBERT load
    safe_ticker = sanitize_filename(ticker)
    sentiment_cache_file = safe_path_join(
        os.path.join("data", "processed"), f"{safe_ticker}_sentiment.csv"
    )
    if os.path.exists(sentiment_cache_file) and (use_cache or cache_duration > 0):
        sentiment_analyzer = None
    else:
        sentiment_analyzer = _load_sentiment_analyzer()

    news_with_sentiment_df = get_sentiment(
        news_df, sentiment_analyzer, ticker, cache_duration_hours=cache_duration
    )

    # 3. Feature Engineering
    logger.info("Creating features...")
    price_history_with_indicators = create_technical_indicators(price_history_df)
    daily_sentiment = aggregate_sentiment_scores(news_with_sentiment_df)
    features_df = create_features(
        price_history_with_indicators, daily_sentiment, vix_df
    )
    features_df = features_df.dropna().sort_index()

    # Memory Optimization (Downcast float64 to float32 for 50% RAM reduction)
    from src.utils import optimize_dataframe_memory

    features_df = optimize_dataframe_memory(features_df)
    price_history_with_indicators = optimize_dataframe_memory(
        price_history_with_indicators
    )

    logger.info(f"Preprocessing for {ticker} complete. Shape: {features_df.shape}")
    return features_df, price_history_with_indicators, news_with_sentiment_df
