"""Unit tests for zero-cost SEC EDGAR XBRL fundamental parser."""

from src.sec_xbrl_fundamentals import (
    _load_cache,
    _save_cache,
    parse_company_facts,
)


def _sample_company_facts() -> dict:
    return {
        "cik": 1045810,
        "entityName": "NVIDIA CORP",
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "val": 60_922_000_000,
                                "end": "2024-01-28",
                                "filed": "2024-02-21",
                                "form": "10-K",
                            },
                            {
                                "val": 130_497_000_000,
                                "end": "2025-01-26",
                                "filed": "2025-02-26",
                                "form": "10-K",
                            },
                        ]
                    }
                },
                "NetIncomeLoss": {
                    "units": {
                        "USD": [
                            {
                                "val": 72_880_000_000,
                                "end": "2025-01-26",
                                "filed": "2025-02-26",
                                "form": "10-K",
                            }
                        ]
                    }
                },
                "OperatingIncomeLoss": {
                    "units": {
                        "USD": [
                            {
                                "val": 81_453_000_000,
                                "end": "2025-01-26",
                                "filed": "2025-02-26",
                                "form": "10-K",
                            }
                        ]
                    }
                },
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {
                        "USD": [
                            {
                                "val": 64_089_000_000,
                                "end": "2025-01-26",
                                "filed": "2025-02-26",
                                "form": "10-K",
                            }
                        ]
                    }
                },
                "PaymentsToAcquirePropertyPlantAndEquipment": {
                    "units": {
                        "USD": [
                            {
                                "val": 3_236_000_000,
                                "end": "2025-01-26",
                                "filed": "2025-02-26",
                                "form": "10-K",
                            }
                        ]
                    }
                },
                "Assets": {
                    "units": {
                        "USD": [
                            {
                                "val": 111_601_000_000,
                                "end": "2025-01-26",
                                "filed": "2025-02-26",
                                "form": "10-K",
                            }
                        ]
                    }
                },
                "StockholdersEquity": {
                    "units": {
                        "USD": [
                            {
                                "val": 79_327_000_000,
                                "end": "2025-01-26",
                                "filed": "2025-02-26",
                                "form": "10-K",
                            }
                        ]
                    }
                },
                "AssetsCurrent": {
                    "units": {
                        "USD": [
                            {
                                "val": 80_126_000_000,
                                "end": "2025-01-26",
                                "filed": "2025-02-26",
                                "form": "10-K",
                            }
                        ]
                    }
                },
                "LiabilitiesCurrent": {
                    "units": {
                        "USD": [
                            {
                                "val": 18_047_000_000,
                                "end": "2025-01-26",
                                "filed": "2025-02-26",
                                "form": "10-K",
                            }
                        ]
                    }
                },
            }
        },
    }


def test_parse_company_facts_latest_and_ratios():
    parsed = parse_company_facts("NVDA", _sample_company_facts())
    assert parsed["ticker"] == "NVDA"
    assert parsed["cik"] == "0001045810"
    assert parsed["source"] == "sec_edgar_xbrl"
    assert parsed["is_real_data"] is True
    info = parsed["info"]
    assert info["totalRevenue"] == 130_497_000_000
    assert info["freeCashflow"] == 64_089_000_000 - 3_236_000_000
    assert round(info["operatingMargins"], 4) == round(81_453 / 130_497, 4)
    assert round(info["currentRatio"], 2) == round(80_126 / 18_047, 2)


def test_parse_company_facts_point_in_time_causality():
    """Respects SEC filed date so future 10-Ks never leak into historical snapshots."""
    parsed = parse_company_facts(
        "NVDA", _sample_company_facts(), as_of_date="2024-06-01"
    )
    assert parsed["info"]["totalRevenue"] == 60_922_000_000
    assert parsed["filed_dates"]["totalRevenue"] == "2024-02-21"


def test_sec_xbrl_cache_roundtrip(tmp_path):
    parsed = parse_company_facts("NVDA", _sample_company_facts())
    _save_cache("NVDA", parsed, cache_dir=tmp_path)
    loaded = _load_cache("NVDA", cache_dir=tmp_path)
    assert loaded is not None
    assert loaded["info"]["totalRevenue"] == 130_497_000_000
