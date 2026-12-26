"""Tests de comportement du modèle Olist Delay (Séance 12 — TP10 Sprint 3).

Vérifie :
1. Direction : dégrader une variable de risque augmente la probabilité de retard.
2. Invariance : l'ordre des champs dans le dictionnaire d'entrée ne change pas la prédiction.
3. Cas extrême : une commande longue distance avec vendeur saturé et délai très serré dépasse le seuil.
4. Qualité minimale au seuil configuré (`get_settings().threshold`).
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from olist_delay.config import ALL_FEATURES, ROOT, get_settings
from olist_delay.data import temporal_split
from olist_delay.evaluation import matrice_confusion, metriques
from olist_delay.features import add_engineered_features
from olist_delay.predict import DelayPredictor
from olist_delay.train import train_and_save

COMMANDE_NORMALE: dict = {
    "price": 120.0,
    "freight_value": 18.0,
    "n_items": 1,
    "n_sellers": 1,
    "product_weight_g": 800.0,
    "product_volume_cm3": 3000.0,
    "estimated_days": 22.0,
    "shipping_limit_days": 5.0,
    "distance_km": 220.0,
    "seller_state": "SP",
    "customer_state": "SP",
    "product_category_name": "beleza_saude",
    "same_city": False,
    "seller_orders_7d": 3.0,
    "seller_orders_30d": 12.0,
    "seller_past_orders": 40.0,
    "seller_past_late_rate": 0.04,
}

# Dégradations attendues qui augmentent le risque de retard
DEGRADATIONS: dict[str, dict] = {
    "distance_km": {"distance_km": 2500.0},
    "estimated_days_serre": {"estimated_days": 5.0},
    "seller_past_late_rate": {"seller_past_late_rate": 0.45},
    "seller_orders_7d": {"seller_orders_7d": 55.0},
}


def _make_causal_dataset(n: int = 450, seed: int = 7) -> pd.DataFrame:
    """Mini jeu déterministe avec relation causale réaliste (pour CI sans CSV Kaggle)."""
    rng = np.random.default_rng(seed)
    base = datetime(2017, 3, 1, 9, 0)
    seller_states = rng.choice(["SP", "MG", "PR"], size=n, p=[0.65, 0.2, 0.15])
    customer_states = rng.choice(["SP", "RJ", "BA", "CE"], size=n, p=[0.4, 0.2, 0.2, 0.2])
    dist = np.where(seller_states == customer_states, rng.uniform(20, 350, n), rng.uniform(500, 2600, n))
    est_days = rng.uniform(8, 28, n)
    seller_ids = rng.choice([f"s_{k}" for k in range(12)], size=n)
    # Vendeurs s_0..s_2 régulièrement en retard
    bad_seller = np.isin(seller_ids, ["s_0", "s_1", "s_2"]).astype(float)
    real_days = np.clip(
        4.0 + dist / 140.0 + bad_seller * 9.0 + rng.normal(0, 2.0, n),
        1.0,
        65.0,
    )
    is_late = (real_days > est_days).astype(int)

    purchases = [base + timedelta(days=int(i * 1.1), hours=int(rng.integers(0, 24))) for i in range(n)]
    raw = pd.DataFrame({
        "order_id": [f"c_{i:05d}" for i in range(n)],
        "customer_id": [f"u_{i:05d}" for i in range(n)],
        "order_purchase_timestamp": pd.to_datetime(purchases),
        "order_delivered_customer_date": pd.to_datetime(
            [p + timedelta(days=float(d)) for p, d in zip(purchases, real_days, strict=True)]
        ),
        "order_estimated_delivery_date": pd.to_datetime(
            [p + timedelta(days=float(e)) for p, e in zip(purchases, est_days, strict=True)]
        ),
        "shipping_limit_date": pd.to_datetime([p + timedelta(days=4) for p in purchases]),
        "delivery_days": real_days,
        "is_late": is_late,
        "price": rng.uniform(30, 400, n),
        "freight_value": rng.uniform(10, 60, n),
        "n_items": np.ones(n, dtype=int),
        "n_sellers": np.ones(n, dtype=int),
        "seller_id": seller_ids,
        "product_weight_g": rng.uniform(300, 4000, n),
        "product_volume_cm3": rng.uniform(1000, 15000, n),
        "product_category_name": rng.choice(["cama_mesa_banho", "beleza_saude"], size=n),
        "customer_city": ["sao paulo" if s == "SP" else "fortaleza" for s in customer_states],
        "customer_state": customer_states,
        "seller_city": ["sao paulo" if s == "SP" else "curitiba" for s in seller_states],
        "seller_state": seller_states,
        "distance_km": dist,
    })
    return add_engineered_features(raw)


@pytest.fixture
def causal_predictor(tmp_path, monkeypatch):
    df = _make_causal_dataset()
    monkeypatch.setenv("OLIST_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("OLIST_LOG_DIR", str(tmp_path / "logs"))
    train_and_save(
        df,
        model_type="logreg",
        scale_pos_weight=3.0,
        threshold_override=get_settings().threshold,
        log_mlflow=False,
    )
    return DelayPredictor.load(), df


@pytest.mark.parametrize("cas", ["distance_km", "estimated_days_serre", "seller_past_late_rate"])
def test_direction_risque(causal_predictor, cas):
    predictor, _ = causal_predictor
    p_base = predictor.predict(COMMANDE_NORMALE)["late_probability"]
    modifie = {**COMMANDE_NORMALE, **DEGRADATIONS[cas]}
    p_mod = predictor.predict(modifie)["late_probability"]
    assert p_mod > p_base, f"Dégrader {cas} doit augmenter le risque ({p_base} -> {p_mod})"


def test_invariance_ordre_des_champs(trained_env):
    predictor = DelayPredictor.load()
    p1 = predictor.predict(COMMANDE_NORMALE)["late_probability"]
    inverse = dict(reversed(list(COMMANDE_NORMALE.items())))
    p2 = predictor.predict(inverse)["late_probability"]
    assert p1 == pytest.approx(p2, abs=1e-6)


def test_cas_extreme_depasse_le_seuil(causal_predictor):
    predictor, _ = causal_predictor
    extreme = {
        **COMMANDE_NORMALE,
        "distance_km": 2600.0,
        "customer_state": "CE",
        "estimated_days": 5.0,
        "seller_past_late_rate": 0.45,
        "seller_orders_7d": 50.0,
    }
    res = predictor.predict(extreme)
    assert res["late_probability"] >= get_settings().threshold
    assert res["is_late"] is True


def test_qualite_minimale_au_seuil_choisi(causal_predictor):
    predictor, df = causal_predictor
    _, _, test_df = temporal_split(df)
    proba = predictor.classifier.predict_proba(test_df[list(ALL_FEATURES)])[:, 1]
    mc = matrice_confusion(test_df["is_late"].to_numpy(), proba, seuil=get_settings().threshold)
    m = metriques(mc)
    assert m["rappel"] >= 0.40
    assert m["precision"] >= 0.15


def test_criteres_acceptation_modele_reel_si_present():
    """Si le modèle Olist réel est entraîné localement, vérifie tous les critères d'acceptation."""
    metrics_path = ROOT / "models" / "metrics.json"
    if not metrics_path.exists():
        pytest.skip("Artefacts réels non générés dans cet environnement (ex. CI sans Kaggle CSV)")
    import json

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["smote_used"] is False
    assert metrics["threshold"] == pytest.approx(get_settings().threshold, abs=1e-4)
    assert metrics["classification_test"]["pr_auc"] >= 0.12
    assert metrics["classification_test"]["recall"] >= 0.40
    assert metrics["classification_test"]["precision"] >= 0.10
    assert metrics["regression_test"]["mae_days"] <= 4.0
