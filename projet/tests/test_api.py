"""Tests de l'API FastAPI : authentification, rôles, validation Pydantic, CORS, prédiction, alertes et RAG."""
from __future__ import annotations

import json

import pytest

from olist_delay.api.main import app, get_embed, get_llm_reponse, get_llm_signalement, state
from olist_delay.rag.index import construire_index
from tests.test_llm_rag_security import VALIDE_SIG, faux_embed, faux_llm

OP = {"X-API-Key": "test-operateur-key"}
ADMIN = {"X-API-Key": "test-admin-key"}

VALID_ORDER = {
    "price": 149.9,
    "freight_value": 24.5,
    "n_items": 1,
    "n_sellers": 1,
    "product_weight_g": 1200.0,
    "product_volume_cm3": 4500.0,
    "estimated_days": 14.0,
    "shipping_limit_days": 5.0,
    "seller_state": "SP",
    "customer_state": "BA",
    "product_category_name": "cama_mesa_banho",
}


@pytest.fixture
def rag_api(client, tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "proc.md").write_text("La revue quotidienne des alertes démarre à 9 h.", encoding="utf-8")
    (corpus / "tarifs.md").write_text(
        "<!-- acces: admin -->\nLe tarif Express Sudeste est de 14,50 R$.", encoding="utf-8"
    )
    monkeypatch.setenv("OLIST_CORPUS_DIR", str(corpus))
    monkeypatch.setenv("OLIST_INDEX_DIR", str(tmp_path / "rag_index"))
    state["index"] = construire_index(corpus, faux_embed)
    app.dependency_overrides[get_embed] = lambda: faux_embed
    yield client
    app.dependency_overrides.clear()


def test_health_is_public(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["model_loaded"] is True


def test_predict_requires_valid_key(client):
    assert client.post("/v1/predict", json=VALID_ORDER).status_code == 401
    assert client.post("/v1/predict", json=VALID_ORDER, headers={"X-API-Key": "wrong"}).status_code == 401


def test_whoami_returns_role_for_valid_keys(client):
    assert client.get("/v1/whoami").status_code == 401
    assert client.get("/v1/whoami", headers=OP).json()["role"] == "operateur"
    assert client.get("/v1/whoami", headers=ADMIN).json()["role"] == "admin"


def test_predict_and_alerts_work_with_operator_key(client):
    r = client.post("/v1/predict", json=VALID_ORDER, headers=OP)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["late_probability"] <= 1.0
    assert len(body["shap_factors"]) == 5

    alerts_all = client.get("/v1/alerts", params={"only_alerts": False}, headers=OP)
    assert alerts_all.status_code == 200
    assert len(alerts_all.json()) >= 1


def test_predict_rejects_invalid_state_or_extra_leakage_field(client):
    bad_state = {**VALID_ORDER, "customer_state": "XX"}
    assert client.post("/v1/predict", json=bad_state, headers=OP).status_code == 422

    leak_field = {**VALID_ORDER, "review_score": 1}
    assert client.post("/v1/predict", json=leak_field, headers=OP).status_code == 422


def test_cors_allows_streamlit_and_blocks_unknown_origin(client):
    ok = client.options(
        "/v1/predict",
        headers={
            "Origin": "http://localhost:8501",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,x-api-key",
        },
    )
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:8501"

    bad = client.options(
        "/v1/predict",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in bad.headers


def test_rag_role_isolation_and_reindex_admin_only(rag_api):
    llm_op = faux_llm(json.dumps({"reponse": "Je ne trouve pas.", "sources": []}))
    app.dependency_overrides[get_llm_reponse] = lambda: llm_op
    r_op = rag_api.post("/v1/question", json={"question": "tarif Express Sudeste"}, headers=OP)
    assert r_op.status_code == 200
    assert all("14,50" not in c for c in llm_op.consignes)

    llm_adm = faux_llm(json.dumps({"reponse": "14,50 R$.", "sources": ["tarifs.md"]}))
    app.dependency_overrides[get_llm_reponse] = lambda: llm_adm
    r_adm = rag_api.post("/v1/question", json={"question": "tarif Express Sudeste"}, headers=ADMIN)
    assert r_adm.status_code == 200
    assert r_adm.json()["sources"] == ["tarifs.md"]

    assert rag_api.post("/v1/reindex", headers=OP).status_code == 403
    r_re = rag_api.post("/v1/reindex", headers=ADMIN)
    assert r_re.status_code == 200
    assert r_re.json()["morceaux"] == 2


def test_question_too_long_returns_422_and_missing_index_returns_503(rag_api):
    assert rag_api.post("/v1/question", json={"question": "x" * 501}, headers=OP).status_code == 422
    state["index"] = None
    r = rag_api.post("/v1/question", json={"question": "revue quotidienne ?"}, headers=OP)
    assert r.status_code == 503


def test_claim_extraction_and_bad_llm_502(rag_api):
    app.dependency_overrides[get_llm_signalement] = lambda: faux_llm(VALIDE_SIG)
    r = rag_api.post("/v1/claim", json={"message": "Colis bloqué à RJ depuis 4 jours"}, headers=OP)
    assert r.status_code == 200
    assert r.json()["categorie"] == "colis_bloque"

    app.dependency_overrides[get_llm_signalement] = lambda: faux_llm("pas json", "toujours pas")
    assert rag_api.post("/v1/claim", json={"message": "Colis bloqué"}, headers=OP).status_code == 502
