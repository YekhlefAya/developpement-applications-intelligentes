"""Simule l'envoi de vraies commandes du jeu de test Olist vers l'API (normal ou crise saisonnière).

Usage :
    python -m olist_delay.simulate --key <CLE_API> --n 50
    python -m olist_delay.simulate --key <CLE_API> --n 50 --stress-peak
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from olist_delay.client import OlistClient
from olist_delay.config import get_settings
from olist_delay.data import temporal_split


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m olist_delay.simulate")
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--key", required=True, help="Clé API (X-API-Key)")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--stress-peak",
        action="store_true",
        help="Simule une crise transporteur (routes longues + tension 14j à 18 %, pour tester drift.py)",
    )
    args = p.parse_args(sys.argv[1:] if argv is None else argv)

    s = get_settings()
    df = pd.read_parquet(s.processed_path)
    _, _, test_df = temporal_split(df)
    sample = test_df.sample(n=min(args.n, len(test_df)), random_state=args.seed)

    client = OlistClient(args.url, api_key=args.key)
    alerts = 0
    for _, row in sample.iterrows():
        payload = {
            "price": float(row["price"]),
            "freight_value": float(row["freight_value"]),
            "n_items": int(row["n_items"]),
            "n_sellers": int(row["n_sellers"]),
            "product_weight_g": float(row["product_weight_g"]),
            "product_volume_cm3": float(row["product_volume_cm3"]),
            "estimated_days": float(row["estimated_days"]) * (0.6 if args.stress_peak else 1.0),
            "shipping_limit_days": float(row["shipping_limit_days"]),
            "distance_km": float(row["distance_km"]) * (2.5 if args.stress_peak else 1.0),
            "seller_state": str(row["seller_state"]),
            "customer_state": str(row["customer_state"]),
            "product_category_name": str(row["product_category_name"]),
            "same_city": bool(row["same_city"] > 0.5),
            "purchase_timestamp": row["order_purchase_timestamp"].isoformat(),
            "seller_orders_7d": float(row["seller_orders_7d"]) * (3.0 if args.stress_peak else 1.0),
            "seller_orders_30d": float(row["seller_orders_30d"]),
            "market_recent_late_rate_14d": 0.18 if args.stress_peak else float(row["market_recent_late_rate_14d"]),
        }
        res = client.predict(payload)
        if res["is_late"]:
            alerts += 1

    print(f"{len(sample)} commandes réelles envoyées à {args.url} : {alerts} alertes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
