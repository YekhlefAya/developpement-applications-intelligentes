"""Interface ligne de commande : olist-predict (package installable, style TP4)."""
from __future__ import annotations

import argparse
import json
import sys

from olist_delay.predict import DelayPredictor


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="olist-predict",
        description="Prédire le risque de retard d'une commande Olist",
    )
    p.add_argument("--price", type=float, required=True, help="Prix total (R$)")
    p.add_argument("--freight", type=float, required=True, help="Frais de port (R$)")
    p.add_argument("--weight", type=float, default=800.0, help="Poids (g)")
    p.add_argument("--volume", type=float, default=3500.0, help="Volume (cm3)")
    p.add_argument("--estimated-days", type=float, required=True, help="Délai promis par Olist (jours)")
    p.add_argument("--seller-state", default="SP", help="État du vendeur (ex. SP)")
    p.add_argument("--customer-state", default="RJ", help="État du client (ex. RJ)")
    p.add_argument("--category", default="cama_mesa_banho", help="Catégorie produit")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)

    predictor = DelayPredictor.load()
    result = predictor.predict({
        "price": args.price,
        "freight_value": args.freight,
        "product_weight_g": args.weight,
        "product_volume_cm3": args.volume,
        "estimated_days": args.estimated_days,
        "seller_state": args.seller_state,
        "customer_state": args.customer_state,
        "product_category_name": args.category,
    })
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
