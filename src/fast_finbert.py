"""
Lightweight Low-Latency Headline Sentiment Engine (Zero Hugging Face / transformers).

Uses the deterministic `EventClassifierModel` (slang normalization, earnings/fraud/dilution
event detection, sentiment bias, urgency) plus a SHA-256 in-memory cache (<0.05ms per hit).
Keeps the `FastFinBERTEngine` / `get_fast_finbert_engine` interface for backward compatibility
after removing `transformers` and `models/finbert-fine-tuned/`.
"""

import hashlib
import time
from typing import Any, Dict, List, Optional

from src.event_classifier_model import EventClassifierModel
from src.utils import get_logger

logger = get_logger(__name__)


class FastFinBERTEngine:
    """Zero-dependency headline sentiment & event scorer (replaces FinBERT/transformers)."""

    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(FastFinBERTEngine, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(
        self, model_name: str = "event-lexical-v1", use_int8_quantization: bool = False
    ):
        if self._initialized:
            return
        self.model_name = model_name
        self.use_quant = False
        self.device = "cpu"
        self.tokenizer = None
        self.model = None
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._max_cache_size = 50000
        self.companion_model = EventClassifierModel()
        logger.info(
            "Initialized lightweight headline sentiment engine (FinBERT/transformers removed)."
        )
        self._initialized = True

    def _hash_text(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def predict_single(self, text: str, ticker: Optional[str] = None) -> Dict[str, Any]:
        """Score a single headline via EventClassifierModel with SHA-256 caching."""
        t0 = time.perf_counter()
        if not text or not str(text).strip():
            return {
                "sentiment_label": "neutral",
                "sentiment_score": 0.0,
                "prob_positive": 0.0,
                "prob_negative": 0.0,
                "prob_neutral": 1.0,
                "confidence": 0.5,
                "event_classification": None,
                "latency_ms": 0.01,
            }

        event_meta = self.companion_model.classify(text)
        clean_text = event_meta["cleaned_text"]

        h_key = self._hash_text(clean_text)
        if h_key in self._cache:
            res = dict(self._cache[h_key])
            res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 4)
            res["cache_hit"] = True
            return res

        bias = float(event_meta.get("sentiment_bias", 0.0))
        if bias > 0.0:
            prob_pos = min(0.95, 0.55 + 0.40 * min(1.0, bias))
            prob_neg = max(0.02, 0.15 * (1.0 - min(1.0, bias)))
            prob_neu = max(0.0, 1.0 - prob_pos - prob_neg)
        elif bias < 0.0:
            mag = min(1.0, abs(bias))
            prob_neg = min(0.95, 0.55 + 0.40 * mag)
            prob_pos = max(0.02, 0.15 * (1.0 - mag))
            prob_neu = max(0.0, 1.0 - prob_pos - prob_neg)
        else:
            prob_pos, prob_neg, prob_neu = 0.10, 0.10, 0.80

        scores = {"positive": prob_pos, "negative": prob_neg, "neutral": prob_neu}
        best_label = max(scores, key=lambda k: scores[k])
        signed_polarity = round(prob_pos - prob_neg, 4)

        result = {
            "sentiment_label": best_label,
            "sentiment_score": signed_polarity,
            "prob_positive": round(prob_pos, 4),
            "prob_negative": round(prob_neg, 4),
            "prob_neutral": round(prob_neu, 4),
            "confidence": round(scores[best_label], 4),
            "event_type": event_meta["event_type"],
            "urgency_score": event_meta["urgency_score"],
            "is_material": event_meta["is_material"],
            "cache_hit": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

        if len(self._cache) < self._max_cache_size:
            self._cache[h_key] = result
        return result

    def predict_batch(
        self, texts: List[str], chunk_size: int = 32
    ) -> List[Dict[str, Any]]:
        """Score a batch of headlines."""
        return [self.predict_single(t) for t in texts]


def get_fast_finbert_engine() -> FastFinBERTEngine:
    """Singleton getter for FastFinBERTEngine."""
    return FastFinBERTEngine()
