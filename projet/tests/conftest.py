"""Fixtures pytest partagées (aucun appel réseau, aucun Ollama, aucun gros CSV requis en CI)."""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from olist_delay.features import add_engineered_features
from olist_delay.train import train_and_save


def make_mini_orders(n: int = 320, seed: int = 42) -> pd.DataFrame:
    """Mini jeu tabulaire au format exact d'Olist (uniquement pour les tests unitaires en CI)."""
    rng = np.random.default_rng(seed)
    base = datetime(2017, 2, 1, 10, 0)
    seller_states = rng.choice(["SP", "MG", "PR", "RJ"], size=n, p=[0.6, 0.15, 0.15, 0.1])
    customer_states = rng.choice(
        ["SP", "RJ", "MG", "BA", "RS", "CE"],
        size=n,
        p=[0.4, 0.15, 0.15, 0.12, 0.1, 0.08],
    )
    dist = np.where(seller_states == customer_states, rng.uniform(5, 250, n), rng.uniform(350, 2600, n))
    est_days = np.clip(6 + dist / 150.0 + rng.normal(0, 3, n), 4, 45)
    real_days = np.clip(4 + dist / 180.0 + rng.exponential(3.0, n), 1, 60)
    is_late = (real_days > est_days).astype(int)

    # S'assurer qu'il y a toujours suffisamment de retards dans chaque tranche temporelle pour pytest
    late_idx = rng.choice(n, size=max(n // 8, 25), replace=False)
    real_days[late_idx] = est_days[late_idx] + rng.uniform(2, 10, len(late_idx))
    is_late = (real_days > est_days).astype(int)

    purchases = [base + timedelta(days=int(i * 1.6), hours=int(rng.integers(0, 24))) for i in range(n)]
    delivered = [p + timedelta(days=float(d)) for p, d in zip(purchases, real_days, strict=True)]
    estimated = [p + timedelta(days=float(e)) for p, e in zip(purchases, est_days, strict=True)]
    ship_lim = [p + timedelta(days=float(rng.uniform(2, 7))) for p in purchases]

    raw = pd.DataFrame({
        "order_id": [f"ord_{i:05d}" for i in range(n)],
        "customer_id": [f"cust_{i:05d}" for i in range(n)],
        "order_purchase_timestamp": pd.to_datetime(purchases),
        "order_delivered_customer_date": pd.to_datetime(delivered),
        "order_estimated_delivery_date": pd.to_datetime(estimated),
        "shipping_limit_date": pd.to_datetime(ship_lim),
        "delivery_days": real_days,
        "is_late": is_late,
        "price": rng.uniform(20, 450, n),
        "freight_value": rng.uniform(10, 65, n),
        "n_items": rng.integers(1, 4, n),
        "n_sellers": np.ones(n, dtype=int),
        "seller_id": rng.choice([f"s_{k}" for k in range(25)], size=n),
        "product_weight_g": rng.uniform(150, 5000, n),
        "product_volume_cm3": rng.uniform(500, 20000, n),
        "product_category_name": rng.choice(
            ["cama_mesa_banho", "beleza_saude", "esporte_lazer", "informatica"],
            size=n,
        ),
        "customer_city": ["sao paulo" if s == "SP" else "salvador" for s in customer_states],
        "customer_state": customer_states,
        "seller_city": ["sao paulo" if s == "SP" else "curitiba" for s in seller_states],
        "seller_state": seller_states,
        "distance_km": dist,
    })
    return add_engineered_features(raw)


@pytest.fixture(scope="session")
def mini_df() -> pd.DataFrame:
    return make_mini_orders()


@pytest.fixture
def project_env(tmp_path, monkeypatch, mini_df):
    """Environnement isolé avec chemins temporaires et clés API de test."""
    proc = tmp_path / "processed" / "orders_features.parquet"
    proc.parent.mkdir(parents=True, exist_ok=True)
    mini_df.to_parquet(proc, index=False)

    monkeypatch.setenv("OLIST_PROCESSED_PATH", str(proc))
    monkeypatch.setenv("OLIST_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("OLIST_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("OLIST_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("OLIST_API_KEY", "test-operateur-key")
    monkeypatch.setenv("OLIST_ADMIN_KEY", "test-admin-key")
    monkeypatch.setenv("OLIST_CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    return tmp_path


@pytest.fixture
def trained_env(project_env, mini_df):
    """Entraîne un modèle rapide dans tmp_path (sans MLflow) pour les tests d'API et de prédiction."""
    train_and_save(mini_df, model_type="logreg", scale_pos_weight=3.0, log_mlflow=False)
    return project_env


@pytest.fixture
def client(trained_env):
    from fastapi.testclient import TestClient

    from olist_delay.api.main import app

    with TestClient(app) as c:
        yield c
