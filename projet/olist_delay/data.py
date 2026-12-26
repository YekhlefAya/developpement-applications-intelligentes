"""Chargement et nettoyage des 6 CSV réels Olist + découpage temporel sans fuite.

Usage : python -m olist_delay.data
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from olist_delay.config import ALL_FEATURES, FORBIDDEN_LEAKAGE_COLUMNS, get_settings
from olist_delay.features import STATE_CENTROIDS, add_engineered_features, haversine_km

REQUIRED_CSV_FILES: tuple[str, ...] = (
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_products_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_sellers_dataset.csv",
    "olist_geolocation_dataset.csv",
)


def load_raw_olist(raw_dir: Path) -> pd.DataFrame:
    """Assemble les 6 tables réelles Olist (jamais les avis clients ni les paiements)."""
    missing = [f for f in REQUIRED_CSV_FILES if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Fichiers CSV Olist manquants dans {raw_dir} : {', '.join(missing)}. "
            "Téléchargez olistbr/brazilian-ecommerce depuis Kaggle."
        )

    orders = pd.read_csv(
        raw_dir / "olist_orders_dataset.csv",
        parse_dates=[
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    items = pd.read_csv(
        raw_dir / "olist_order_items_dataset.csv",
        parse_dates=["shipping_limit_date"],
    )
    products = pd.read_csv(raw_dir / "olist_products_dataset.csv")
    customers = pd.read_csv(raw_dir / "olist_customers_dataset.csv")
    sellers = pd.read_csv(raw_dir / "olist_sellers_dataset.csv")
    geo = pd.read_csv(
        raw_dir / "olist_geolocation_dataset.csv",
        usecols=["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"],
    )

    # 1. Filtrer les commandes livrées valides (exclusion de 2016 quasi vide et des dates incohérentes)
    orders = orders[orders["order_status"] == "delivered"].copy()
    orders = orders.dropna(
        subset=["order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"]
    )
    orders = orders[orders["order_purchase_timestamp"] >= "2017-01-01"]
    orders["delivery_days"] = (
        orders["order_delivered_customer_date"] - orders["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0
    orders = orders[(orders["delivery_days"] > 0) & (orders["delivery_days"] <= 210)].copy()

    # Cible classification : retard réel par rapport à la date promise
    orders["is_late"] = (
        orders["order_delivered_customer_date"] > orders["order_estimated_delivery_date"]
    ).astype(int)

    # 2. Agréger les articles + dimensions produit au niveau commande
    products["product_volume_cm3"] = (
        products["product_length_cm"] * products["product_height_cm"] * products["product_width_cm"]
    )
    items_prod = items.merge(
        products[["product_id", "product_category_name", "product_weight_g", "product_volume_cm3"]],
        on="product_id",
        how="left",
    )
    items_agg = (
        items_prod.sort_values(["order_id", "price"], ascending=[True, False])
        .groupby("order_id", as_index=False)
        .agg(
            price=("price", "sum"),
            freight_value=("freight_value", "sum"),
            n_items=("order_item_id", "count"),
            n_sellers=("seller_id", "nunique"),
            seller_id=("seller_id", "first"),
            shipping_limit_date=("shipping_limit_date", "min"),
            product_weight_g=("product_weight_g", "sum"),
            product_volume_cm3=("product_volume_cm3", "sum"),
            product_category_name=("product_category_name", "first"),
        )
    )

    # 3. Médiane des coordonnées GPS par préfixe postal (nettoyage des points aberrants hors Brésil)
    geo = geo[
        geo["geolocation_lat"].between(-35.0, 6.0)
        & geo["geolocation_lng"].between(-75.0, -32.0)
    ]
    zip_coords = geo.groupby("geolocation_zip_code_prefix", as_index=False).agg(
        lat=("geolocation_lat", "median"),
        lng=("geolocation_lng", "median"),
    )

    # 4. Jointures commandes + articles + clients + vendeurs + géolocalisation
    df = (
        orders[
            [
                "order_id",
                "customer_id",
                "order_purchase_timestamp",
                "order_delivered_customer_date",
                "order_estimated_delivery_date",
                "delivery_days",
                "is_late",
            ]
        ]
        .merge(items_agg, on="order_id", how="inner")
        .merge(
            customers[["customer_id", "customer_zip_code_prefix", "customer_city", "customer_state"]],
            on="customer_id",
            how="left",
        )
        .merge(
            sellers[["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"]],
            on="seller_id",
            how="left",
        )
        .merge(
            zip_coords.rename(columns={"geolocation_zip_code_prefix": "customer_zip_code_prefix",
                                       "lat": "cust_lat", "lng": "cust_lng"}),
            on="customer_zip_code_prefix",
            how="left",
        )
        .merge(
            zip_coords.rename(columns={"geolocation_zip_code_prefix": "seller_zip_code_prefix",
                                       "lat": "sell_lat", "lng": "sell_lng"}),
            on="seller_zip_code_prefix",
            how="left",
        )
    )

    # Repli sur les centroïdes d'État si un préfixe postal manque dans la table géolocalisation
    for prefix, state_col in (("cust", "customer_state"), ("sell", "seller_state")):
        miss = df[f"{prefix}_lat"].isna() | df[f"{prefix}_lng"].isna()
        if miss.any():
            df.loc[miss, f"{prefix}_lat"] = df.loc[miss, state_col].map(
                lambda s: STATE_CENTROIDS.get(str(s), (-23.55, -46.63))[0]
            )
            df.loc[miss, f"{prefix}_lng"] = df.loc[miss, state_col].map(
                lambda s: STATE_CENTROIDS.get(str(s), (-23.55, -46.63))[1]
            )

    df["distance_km"] = haversine_km(
        df["sell_lat"].to_numpy(),
        df["sell_lng"].to_numpy(),
        df["cust_lat"].to_numpy(),
        df["cust_lng"].to_numpy(),
    )
    df = df.sort_values("order_purchase_timestamp").reset_index(drop=True)
    return df


def prepare_dataset(raw_dir: Path, out_path: Path | None = None) -> pd.DataFrame:
    """Construit le jeu de variables complet (100 % données réelles, zéro fuite)."""
    raw = load_raw_olist(raw_dir)
    # Prior calculé sur les 65 % premières commandes (train) uniquement pour éviter toute fuite
    n_train_est = int(len(raw) * 0.65)
    prior_late = float(raw.iloc[:n_train_est]["is_late"].mean())
    prior_days = float(raw.iloc[:n_train_est]["delivery_days"].mean())
    featured = add_engineered_features(raw, prior_late=prior_late, prior_days=prior_days)

    # Vérification stricte anti-fuite : aucune colonne interdite dans ALL_FEATURES
    leaks = set(ALL_FEATURES) & FORBIDDEN_LEAKAGE_COLUMNS
    assert not leaks, f"Fuite de données détectée dans ALL_FEATURES : {leaks}"

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        featured.to_parquet(out_path, index=False)
    return featured


def temporal_split(
    df: pd.DataFrame,
    train_frac: float = 0.65,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Découpage strictement chronologique : train (65 %), validation (15 %), test final (20 %).

    Le jeu de validation sert au réglage du seuil de décision et des hyperparamètres ;
    le jeu de test correspond aux 20 % de commandes les plus récentes (référence de l'étude).
    """
    ordered = df.sort_values("order_purchase_timestamp").reset_index(drop=True)
    n = len(ordered)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    return (
        ordered.iloc[:i_train].copy(),
        ordered.iloc[i_train:i_val].copy(),
        ordered.iloc[i_val:].copy(),
    )


def main() -> int:
    s = get_settings()
    df = prepare_dataset(s.raw_dir, s.processed_path)
    train_df, val_df, test_df = temporal_split(df)
    print(f"Jeu préparé : {len(df)} commandes livrées réelles -> {s.processed_path}")
    print(
        f"  Train : {len(train_df)} ({train_df['is_late'].mean():.2%} retards) | "
        f"Val : {len(val_df)} ({val_df['is_late'].mean():.2%} retards) | "
        f"Test : {len(test_df)} ({test_df['is_late'].mean():.2%} retards)"
    )
    print(f"  Distance médiane : {np.median(df['distance_km']):.1f} km | "
          f"Délai médian : {df['delivery_days'].median():.1f} j")
    return 0


if __name__ == "__main__":
    sys.exit(main())
