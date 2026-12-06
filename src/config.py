# src/config.py
import os
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

# Certified Champion Feature Set (24 Features: 18 Technical + 6 Microstructure / Order Flow)
CHAMPION_FEATURES_24: List[str] = [
    # 18 Pure Technical Features
    "ma7",
    "ma21",
    "sma200",
    "price_to_sma200",
    "ma_spread",
    "rsi",
    "rsi_slope",
    "macd",
    "stochastic_oscillator",
    "return_1d",
    "return_5d",
    "return_21d",
    "bollinger_upper",
    "bollinger_lower",
    "atr",
    "atr_ratio",
    "volatility_21d",
    "volume_ratio",
    # 6 Microstructure / Order Flow Features
    "poc_distance_pct",
    "vwap_distance_pct",
    "vpin_proxy",
    "alpha_money_flow_accel",
    "alpha_vol_skew_20d",
    "alpha_range_vol_ratio",
]

# Production default feature list
FEATURES = CHAMPION_FEATURES_24

# Certified GICS Sector Mapping for Multi-Sector Shared Portfolio
GICS_SECTOR_MAP: Dict[str, str] = {
    # Technology
    "NVDA": "TECH",
    "AAPL": "TECH",
    "MSFT": "TECH",
    "GOOGL": "TECH",
    "META": "TECH",
    "AMD": "TECH",
    # Consumer Discretionary
    "AMZN": "CONSUMER_DISC",
    "TSLA": "CONSUMER_DISC",
    # Industrials
    "CAT": "INDUSTRIALS",
    # Healthcare
    "LLY": "HEALTHCARE",
    "UNH": "HEALTHCARE",
    # Energy
    "XOM": "ENERGY",
    # Financials
    "JPM": "FINANCIALS",
    # Consumer Staples (Control / Low Beta)
    "PG": "STAPLES",
}

# Unified 12-Asset Production Multi-Sector Universe (Negative Control 'PG' Evicted)
UNIFIED_PORTFOLIO_TICKERS: List[str] = [
    "NVDA",
    "AAPL",
    "MSFT",
    "GOOGL",
    "META",
    "AMD",
    "AMZN",
    "CAT",
    "LLY",
    "UNH",
    "XOM",
    "JPM",
]

# Certified Production Champion Strategy Parameters (Freeze for Run 4.0)
CHAMPION_STRATEGY_PARAMS: Dict[str, Any] = {
    "prob_threshold": 0.62,
    "take_profit_atr_mult": 2.5,
    "trailing_stop_atr_mult_bull": 3.0,
    "trailing_stop_atr_mult_bear": 1.5,
    "risk_fraction": 0.02,
    "max_single_position_pct": 0.25,
    "max_single_sector_pct": 0.50,
    "max_gross_leverage": 0.80,
    "min_cash_buffer": 50.0,
    "cash_moat": 1000.0,
    "use_cost_filter": True,
    "cost_filter_hurdle": 2.5,
    "min_atr_pct": 0.0125,
    "use_macro_regime_gate": True,
    "slippage_bps": 1.0,
    "gamma_gap": 1.0,
    "use_breakeven_stop": True,
    "breakeven_trigger_atr": 1.0,
    "committee_weights": {
        "technical": 0.35,
        "sentiment": 0.25,
        "forensic": 0.20,
        "scout": 0.20,
    },
    "calibration_method": "platt",
    "cv_splits": 5,
}

# Hyperparameters for the XGBoost Classifier (regularized for low-noise time series)
XGB_MODEL_PARAMS = {
    "n_estimators": 150,
    "learning_rate": 0.03,
    "max_depth": 3,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "eval_metric": "logloss",
}

# S&P 100 Corporate Company Names Mapping
COMPANY_NAMES: Dict[str, str] = {
    # 1. Information Technology & AI Semiconductors
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corporation",
    "NVDA": "NVIDIA Corporation",
    "AVGO": "Broadcom Inc.",
    "ORCL": "Oracle Corporation",
    "CRM": "Salesforce, Inc.",
    "AMD": "Advanced Micro Devices, Inc.",
    "ADBE": "Adobe Inc.",
    "QCOM": "QUALCOMM Incorporated",
    "TXN": "Texas Instruments Incorporated",
    "INTC": "Intel Corporation",
    "IBM": "International Business Machines Corp.",
    "AMAT": "Applied Materials, Inc.",
    "NOW": "ServiceNow, Inc.",
    "LRCX": "Lam Research Corporation",
    "MU": "Micron Technology, Inc.",
    "PANW": "Palo Alto Networks, Inc.",
    "ADI": "Analog Devices, Inc.",
    "KLAC": "KLA Corporation",
    "SNPS": "Synopsys, Inc.",
    "CDNS": "Cadence Design Systems, Inc.",
    "CRWD": "CrowdStrike Holdings, Inc.",
    "PLTR": "Palantir Technologies Inc.",
    "TSM": "Taiwan Semiconductor Mfg. Co.",
    "ASML": "ASML Holding N.V.",
    # 2. Communication Services & Digital Media
    "GOOGL": "Alphabet Inc.",
    "META": "Meta Platforms, Inc.",
    "NFLX": "Netflix, Inc.",
    "DIS": "The Walt Disney Company",
    "CMCSA": "Comcast Corporation",
    # 3. Consumer Discretionary & E-Commerce
    "AMZN": "Amazon.com, Inc.",
    "TSLA": "Tesla, Inc.",
    "HD": "The Home Depot, Inc.",
    "MCD": "McDonald's Corporation",
    "NKE": "NIKE, Inc.",
    "LOW": "Lowe's Companies, Inc.",
    "BKNG": "Booking Holdings Inc.",
    "SBUX": "Starbucks Corporation",
    "TJX": "The TJX Companies, Inc.",
    "TGT": "Target Corporation",
    "F": "Ford Motor Company",
    # 4. Consumer Staples & Retail Anchors
    "COST": "Costco Wholesale Corporation",
    "WMT": "Walmart Inc.",
    "PG": "The Procter & Gamble Company",
    "KO": "The Coca-Cola Company",
    "PEP": "PepsiCo, Inc.",
    "PM": "Philip Morris International Inc.",
    "MDLZ": "Mondelez International, Inc.",
    "MO": "Altria Group, Inc.",
    "CL": "Colgate-Palmolive Company",
    "KMB": "Kimberly-Clark Corporation",
    # 5. Financials, Banking & Payment Networks
    "JPM": "JPMorgan Chase & Co.",
    "V": "Visa Inc.",
    "MA": "Mastercard Incorporated",
    "BAC": "Bank of America Corporation",
    "WFC": "Wells Fargo & Company",
    "MS": "Morgan Stanley",
    "GS": "The Goldman Sachs Group, Inc.",
    "BLK": "BlackRock, Inc.",
    "SPGI": "S&P Global Inc.",
    "AXP": "American Express Company",
    "C": "Citigroup Inc.",
    "SCHW": "The Charles Schwab Corporation",
    "PGR": "The Progressive Corporation",
    "CB": "Chubb Limited",
    # 6. Healthcare, Biotech & Medical Devices
    "LLY": "Eli Lilly and Company",
    "UNH": "UnitedHealth Group Incorporated",
    "JNJ": "Johnson & Johnson",
    "ABBV": "AbbVie Inc.",
    "MRK": "Merck & Co., Inc.",
    "TMO": "Thermo Fisher Scientific Inc.",
    "ABT": "Abbott Laboratories",
    "PFE": "Pfizer Inc.",
    "DHR": "Danaher Corporation",
    "AMGN": "Amgen Inc.",
    "ISRG": "Intuitive Surgical, Inc.",
    "BMY": "Bristol-Myers Squibb Company",
    "GILD": "Gilead Sciences, Inc.",
    "VRTX": "Vertex Pharmaceuticals Incorporated",
    "MDT": "Medtronic plc",
    # 7. Industrials, Defense & Aerospace
    "CAT": "Caterpillar Inc.",
    "GE": "General Electric Company",
    "UNP": "Union Pacific Corporation",
    "HON": "Honeywell International Inc.",
    "RTX": "RTX Corporation",
    "BA": "The Boeing Company",
    "DE": "Deere & Company",
    "LMT": "Lockheed Martin Corporation",
    "UPS": "United Parcel Service, Inc.",
    "FDX": "FedEx Corporation",
    # 8. Energy, Nuclear Power & Clean Tech
    "XOM": "Exxon Mobil Corporation",
    "CVX": "Chevron Corporation",
    "COP": "ConocoPhillips",
    "SLB": "SLB (Schlumberger Limited)",
    "EOG": "EOG Resources, Inc.",
    "OXY": "Occidental Petroleum Corporation",
    "CEG": "Constellation Energy Corporation",
    "VST": "Vistra Corp.",
    "CCJ": "Cameco Corporation",
    "GEV": "GE Vernova Inc.",
    "ENPH": "Enphase Energy, Inc.",
    "FSLR": "First Solar, Inc.",
    # 9. Cloud SaaS, AI Software & Cybersecurity
    "NET": "Cloudflare, Inc.",
    "DDOG": "Datadog, Inc.",
    "ZS": "Zscaler, Inc.",
    "MDB": "MongoDB, Inc.",
    "SNOW": "Snowflake Inc.",
    "WDAY": "Workday, Inc.",
    "FTNT": "Fortinet, Inc.",
    "OKTA": "Okta, Inc.",
    "HUBS": "HubSpot, Inc.",
    "TEAM": "Atlassian Corporation",
    "ARM": "Arm Holdings plc",
    "SMCI": "Super Micro Computer, Inc.",
    "MRVL": "Marvell Technology, Inc.",
    "ANET": "Arista Networks, Inc.",
    "DELL": "Dell Technologies Inc.",
    "VRT": "Vertiv Holdings Co",
    "MPWR": "Monolithic Power Systems, Inc.",
    # 10. Next-Gen FinTech, Digital Brokerages & Crypto
    "COIN": "Coinbase Global, Inc.",
    "HOOD": "Robinhood Markets, Inc.",
    "SQ": "Block, Inc.",
    "PYPL": "PayPal Holdings, Inc.",
    "AFRM": "Affirm Holdings, Inc.",
    "SOFI": "SoFi Technologies, Inc.",
    "NU": "Nu Holdings Ltd.",
    "MSTR": "MicroStrategy Incorporated",
    # 11. Advanced BioTech & Genomic Innovators
    "REGN": "Regeneron Pharmaceuticals, Inc.",
    "CRSP": "CRISPR Therapeutics AG",
    "BIIB": "Biogen Inc.",
    "DXCM": "DexCom, Inc.",
    "BNTX": "BioNTech SE",
    "MRNA": "Moderna, Inc.",
    "ALNY": "Alnylam Pharmaceuticals, Inc.",
    "ILMN": "Illumina, Inc.",
    # 12. Defense, Space Exploration & Robotics
    "NOC": "Northrop Grumman Corporation",
    "GD": "General Dynamics Corporation",
    "SYM": "Symbotic Inc.",
    "RKLB": "Rocket Lab USA, Inc.",
    # 13. Basic Materials & Specialty Chemicals
    "LIN": "Linde plc",
    "SHW": "The Sherwin-Williams Company",
    "FCX": "Freeport-McMoRan Inc.",
    # 14. Utilities & Power Infrastructure
    "NEE": "NextEra Energy, Inc.",
    "SO": "The Southern Company",
    "ETN": "Eaton Corporation plc",
    # 15. Real Estate & Digital Tower Infrastructure
    "PLD": "Prologis, Inc.",
    "AMT": "American Tower Corporation",
    # 16. Market Benchmarks & Leveraged Alpha ETFs
    "SPY": "SPDR S&P 500 ETF Trust",
    "QQQ": "Invesco QQQ Trust Series 1",
    "IWM": "iShares Russell 2000 ETF",
    "SMH": "VanEck Semiconductor ETF",
    "XBI": "SPDR S&P Biotech ETF",
    "ARKK": "ARK Innovation ETF",
    "TQQQ": "ProShares UltraPro QQQ (3x)",
    "SOXL": "Direxion Daily Semiconductor Bull (3x)",
    "TLT": "iShares 20+ Year Treasury Bond ETF",
    "IBIT": "iShares Bitcoin Trust ETF",
    "OPENAI": "OpenAI, Inc. (Pre-IPO Pipeline)",
    "ANTH": "Anthropic, PBC (Pre-IPO Pipeline)",
}
