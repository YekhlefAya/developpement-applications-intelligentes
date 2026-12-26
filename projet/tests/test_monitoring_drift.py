"""Tests de surveillance (logs, compteurs /stats, absence de PII) et détection de dérive (drift.py)."""
from __future__ import annotations

import json

import pandas as pd

from olist_delay.config import get_settings
from olist_delay.drift import detect_drift, mean_shift
from olist_delay.monitoring import log_prediction
from tests.test_api import OP, VALID_ORDER


def test_stats_and_prediction_log_exclude_pii(client):
    before = client.get("/stats").json()
    r = client.post("/v1/predict", json=VALID_ORDER, headers=OP)
    assert r.status_code == 200
    after = client.get("/stats").json()
    assert after["requests"] > before["requests"]
    assert after["errors"] == before["errors"]

    log_path = get_settings().predictions_log
    assert log_path.exists()
    text = log_path.read_text(encoding="utf-8")
    assert "test-operateur-key" not in text
    entry = json.loads(text.strip().splitlines()[-1])
    for forbidden in ("customer_id", "order_id", "customer_zip_code_prefix", "review_comment_message"):
        assert forbidden not in entry


def test_mean_shift_and_detect_drift():
    assert mean_shift(100.0, 20.0, pd.Series([120.0, 120.0])) == 1.0
    ref = {
        "n_reference": 1000,
        "features": {
            "distance_km": {"mean": 500.0, "std": 300.0},
            "estimated_days": {"mean": 20.0, "std": 5.0},
        },
        "reference_alert_rate": 0.15,
    }
    normal = pd.DataFrame({
        "distance_km": [480.0, 520.0, 510.0, 490.0],
        "estimated_days": [19.0, 21.0, 20.0, 20.0],
        "is_late": [False, False, False, True],
    })
    rep_ok = detect_drift(ref, normal, threshold=1.0)
    assert rep_ok["drifted"] == []

    shifted = pd.DataFrame({
        "distance_km": [1500.0, 1600.0, 1450.0, 1550.0],
        "estimated_days": [20.0, 20.0, 20.0, 20.0],
        "is_late": [False, False, False, True],
    })
    rep_bad = detect_drift(ref, shifted, threshold=1.0)
    assert "distance_km" in rep_bad["drifted"]
    assert "estimated_days" not in rep_bad["drifted"]


def test_log_prediction_appends_valid_jsonl(tmp_path):
    p = tmp_path / "predictions.jsonl"
    log_prediction(
        p,
        VALID_ORDER,
        {
            "distance_km": 1500.0,
            "late_probability": 0.65,
            "is_late": True,
            "risk_level": "eleve",
            "predicted_delivery_days": 16.2,
            "shap_factors": [{"label": "Distance vendeur–client (km)"}],
        },
    )
    lines = p.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["is_late"] is True
