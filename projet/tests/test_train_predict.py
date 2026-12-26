"""Tests d'entraînement (sans SMOTE), prédiction double tâche, SHAP et CLI."""
from __future__ import annotations

import json

from olist_delay.cli import main as cli_main
from olist_delay.config import get_settings
from olist_delay.predict import DelayPredictor
from olist_delay.train import train_and_save


def test_training_uses_zero_smote_and_saves_all_artifacts(project_env, mini_df):
    metrics = train_and_save(mini_df, model_type="lgbm", scale_pos_weight=3.0, log_mlflow=False)
    assert metrics["smote_used"] is False
    assert "classification_test" in metrics
    assert "regression_test" in metrics
    assert "regional_fairness_test" in metrics

    s = get_settings()
    for path in (
        s.classifier_path,
        s.regressor_path,
        s.metadata_path,
        s.metrics_path,
        s.priors_path,
        s.reference_stats_path,
    ):
        assert path.exists(), f"Artefact manquant : {path}"


def test_predictor_returns_probability_days_and_shap_factors(trained_env):
    predictor = DelayPredictor.load()
    res = predictor.predict({
        "price": 180.0,
        "freight_value": 32.0,
        "product_weight_g": 1500.0,
        "product_volume_cm3": 5000.0,
        "estimated_days": 10.0,
        "seller_state": "SP",
        "customer_state": "BA",
        "product_category_name": "cama_mesa_banho",
    })
    assert 0.0 <= res["late_probability"] <= 1.0
    assert isinstance(res["is_late"], bool)
    assert res["risk_level"] in ("faible", "modere", "eleve")
    assert res["predicted_delivery_days"] >= 1.0
    assert len(res["shap_factors"]) == 5
    assert all("label" in f and "impact" in f for f in res["shap_factors"])


def test_cli_olist_predict_outputs_valid_json(trained_env, capsys):
    code = cli_main([
        "--price", "120", "--freight", "25", "--estimated-days", "12",
        "--seller-state", "SP", "--customer-state", "RJ",
    ])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    assert "late_probability" in out
    assert "predicted_delivery_days" in out
