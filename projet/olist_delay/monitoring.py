"""Surveillance 3 niveaux de l'API Olist Delay (style TP7, respect de la vie privée section 8.3).

1. Service  : GET /health
2. Requêtes : middleware + GET /stats (sans jamais logger les clés API ni les données personnelles)
3. Modèle   : logs/predictions.jsonl (variables numériques agrégées + prédiction, sans ID client/CP)
"""
from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

logger = logging.getLogger("olist_delay")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


class RequestStats:
    """Compteurs en mémoire depuis le démarrage de l'API."""

    def __init__(self) -> None:
        self.requests = 0
        self.errors = 0
        self.total_ms = 0.0
        self.by_status: dict[int, int] = {}

    def record(self, status_code: int, ms: float) -> None:
        self.requests += 1
        self.total_ms += ms
        self.by_status[status_code] = self.by_status.get(status_code, 0) + 1
        if status_code >= 500:
            self.errors += 1

    def summary(self) -> dict:
        return {
            "requests": self.requests,
            "errors": self.errors,
            "mean_latency_ms": round(self.total_ms / self.requests, 1) if self.requests else 0.0,
            "by_status": {str(k): v for k, v in sorted(self.by_status.items())},
        }


def log_prediction(path: Path, order: dict, result: dict) -> None:
    """Journalise une prédiction pour la revue quotidienne et la détection de dérive (sans PII)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_mkt = order.get("market_recent_late_rate_14d")
    entry = {
        "time": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seller_state": order.get("seller_state"),
        "customer_state": order.get("customer_state"),
        "product_category_name": order.get("product_category_name"),
        "price": float(order.get("price", 0.0)),
        "freight_value": float(order.get("freight_value", 0.0)),
        "product_weight_g": float(order.get("product_weight_g", 0.0)),
        "estimated_days": float(order.get("estimated_days", 0.0)),
        "distance_km": float(result.get("distance_km", 0.0)),
        "market_recent_late_rate_14d": float(raw_mkt if raw_mkt is not None else 0.068),
        "late_probability": float(result["late_probability"]),
        "is_late": bool(result["is_late"]),
        "risk_level": str(result["risk_level"]),
        "predicted_delivery_days": float(result["predicted_delivery_days"]),
        "top_factor": result["shap_factors"][0]["label"] if result.get("shap_factors") else "",
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_recent_alerts(path: Path, limit: int = 50, only_alerts: bool = True) -> list[dict]:
    """Lit les prédictions récentes pour l'endpoint GET /v1/alerts (triées par risque décroissant)."""
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if not only_alerts or item.get("is_late"):
                rows.append(item)
    rows.sort(key=lambda r: float(r.get("late_probability", 0.0)), reverse=True)
    return rows[:limit]
