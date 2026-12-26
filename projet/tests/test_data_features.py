"""Tests de préparation des variables, géolocalisation, jours fériés et absence totale de fuite temporelle."""
from __future__ import annotations

import pandas as pd

from olist_delay.config import ALL_FEATURES, FORBIDDEN_LEAKAGE_COLUMNS
from olist_delay.data import temporal_split
from olist_delay.features import (
    add_engineered_features,
    build_single_order_features,
    count_brazil_holidays,
    extract_serving_priors,
    haversine_km,
)


def test_haversine_sp_to_rj_is_realistic():
    # São Paulo (-23.55, -46.63) -> Rio de Janeiro (-22.91, -43.17) ~ 360 km
    d = float(haversine_km(-23.55, -46.63, -22.91, -43.17))
    assert 340.0 <= d <= 380.0
    assert float(haversine_km(-23.55, -46.63, -23.55, -46.63)) == 0.0


def test_brazil_holidays_counts_christmas_and_new_year():
    starts = pd.Series(pd.to_datetime(["2017-12-20", "2018-07-02"]))
    ends = pd.Series(pd.to_datetime(["2018-01-03", "2018-07-10"]))
    counts = count_brazil_holidays(starts, ends)
    assert counts[0] == 2.0  # 25/12/2017 + 01/01/2018
    assert counts[1] == 0.0


def test_no_forbidden_leakage_column_in_model_features():
    assert not (set(ALL_FEATURES) & FORBIDDEN_LEAKAGE_COLUMNS)


def test_causal_features_have_zero_future_leakage(mini_df):
    """Modifier un retard futur ne doit jamais changer les variables d'une commande passée."""
    base_cols = [
        "order_id", "customer_id", "order_purchase_timestamp", "order_delivered_customer_date",
        "order_estimated_delivery_date", "shipping_limit_date", "delivery_days", "is_late",
        "price", "freight_value", "n_items", "n_sellers", "seller_id",
        "product_weight_g", "product_volume_cm3", "product_category_name",
        "customer_city", "customer_state", "seller_city", "seller_state", "distance_km",
    ]
    raw1 = mini_df[base_cols].copy()
    raw2 = raw1.copy()
    # Inverser toutes les étiquettes de la deuxième moitié chronologique
    half = len(raw2) // 2
    raw2.loc[half:, "is_late"] = 1 - raw2.loc[half:, "is_late"]

    f1 = add_engineered_features(raw1, prior_late=0.07, prior_days=12.0)
    f2 = add_engineered_features(raw2, prior_late=0.07, prior_days=12.0)

    # Toute commande de la première moitié doit avoir des historiques strictement identiques
    for col in ("seller_past_late_rate", "route_past_late_rate", "market_recent_late_rate_14d"):
        assert (f1.iloc[:half][col].to_numpy() == f2.iloc[:half][col].to_numpy()).all(), f"Fuite sur {col}"


def test_temporal_split_is_strictly_chronological(mini_df):
    tr, va, te = temporal_split(mini_df)
    assert tr["order_purchase_timestamp"].max() <= va["order_purchase_timestamp"].min()
    assert va["order_purchase_timestamp"].max() <= te["order_purchase_timestamp"].min()
    assert len(tr) + len(va) + len(te) == len(mini_df)


def test_single_order_features_matches_contract(mini_df):
    priors = extract_serving_priors(mini_df)
    row = build_single_order_features(
        {
            "price": 120.0,
            "freight_value": 20.0,
            "product_weight_g": 800.0,
            "product_volume_cm3": 3000.0,
            "estimated_days": 14.0,
            "seller_state": "SP",
            "customer_state": "BA",
        },
        priors,
    )
    assert list(row.columns) == list(ALL_FEATURES)
    assert float(row.iloc[0]["distance_km"]) > 1000.0
    assert float(row.iloc[0]["same_state"]) == 0.0
