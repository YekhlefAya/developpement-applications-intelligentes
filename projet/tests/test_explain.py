"""Tests de l'explication globale, locale (base + contributions = logit) et de POST /v1/explain."""
import math

import pytest

from olist_delay.api.main import state
from olist_delay.explain import contributions, importance_globale
from olist_delay.predict import DelayPredictor

EXEMPLE_COMMANDE = {
    "price": 240.0,
    "freight_value": 42.0,
    "product_weight_g": 3200.0,
    "product_volume_cm3": 18000.0,
    "estimated_days": 15.0,
    "shipping_limit_days": 4.0,
    "seller_state": "SP",
    "customer_state": "CE",
    "product_category_name": "moveis_decoracao",
    "same_city": False,
    "seller_orders_7d": 18.0,
    "seller_past_late_rate": 0.18,
}


def test_importance_globale_et_additivite_exacte(trained_env):
    predictor = DelayPredictor.load()
    imp = importance_globale(predictor.classifier)
    assert len(imp) >= 20
    abs_vals = [abs(v) for v in imp.values()]
    assert abs_vals == sorted(abs_vals, reverse=True)

    pred = predictor.predict(EXEMPLE_COMMANDE)
    exp = contributions(
        predictor.classifier,
        EXEMPLE_COMMANDE,
        priors=predictor.priors,
        threshold=float(predictor.metadata["threshold"]),
    )
    somme = exp["base"] + sum(c["contribution"] for c in exp["contributions"])
    assert somme == pytest.approx(exp["logit"], abs=1e-4)

    prob_from_logit = 1.0 / (1.0 + math.exp(-somme))
    assert prob_from_logit == pytest.approx(exp["probabilite"], abs=1e-3)
    assert exp["probabilite"] == pytest.approx(pred["late_probability"], abs=1e-3)

    contribs_abs = [abs(c["contribution"]) for c in exp["contributions"]]
    assert contribs_abs == sorted(contribs_abs, reverse=True)


def test_explain_route_coherent_avec_predict(client):
    headers = {"X-API-Key": "test-operateur-key"}
    r_pred = client.post("/v1/predict", json=EXEMPLE_COMMANDE, headers=headers)
    r_exp = client.post("/v1/explain", json=EXEMPLE_COMMANDE, headers=headers)
    assert r_pred.status_code == 200
    assert r_exp.status_code == 200

    pred = r_pred.json()
    exp = r_exp.json()
    somme = exp["base"] + sum(c["contribution"] for c in exp["contributions"])
    assert somme == pytest.approx(exp["logit"], abs=1e-4)
    assert exp["probabilite"] == pytest.approx(pred["late_probability"], abs=1e-3)
    assert exp["alerte"] == pred["is_late"]


def test_explain_sans_cle_et_sans_modele(client):
    r_no_key = client.post("/v1/explain", json=EXEMPLE_COMMANDE)
    assert r_no_key.status_code == 401

    saved = state.get("predictor")
    state["predictor"] = None
    try:
        r_503 = client.post(
            "/v1/explain",
            json=EXEMPLE_COMMANDE,
            headers={"X-API-Key": "test-operateur-key"},
        )
        assert r_503.status_code == 503
    finally:
        state["predictor"] = saved
