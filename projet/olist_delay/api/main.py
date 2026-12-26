"""API FastAPI d'Olist Delay : prédiction ML + SHAP, alertes quotidiennes et assistant RAG sécurisé.

Lancement : uvicorn olist_delay.api.main:app --reload --env-file .env
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from olist_delay import __version__
from olist_delay.api.schemas import (
    ClaimIn,
    ExplicationOut,
    HealthOut,
    OrderInput,
    PredictionOut,
    QuestionIn,
)
from olist_delay.api.security import require_admin, require_api_key
from olist_delay.config import get_settings
from olist_delay.explain import contributions as compute_contributions
from olist_delay.llm import LLM, Signalement, extraire_signalement, ollama_signalement
from olist_delay.monitoring import RequestStats, log_prediction, logger, read_recent_alerts
from olist_delay.predict import DelayPredictor
from olist_delay.rag.answer import Reponse, ollama_reponse, repondre
from olist_delay.rag.index import Embedder, Index, construire_index, ollama_embed

state: dict = {}
stats = RequestStats()


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    try:
        state["predictor"] = DelayPredictor.load(s)
    except FileNotFoundError:
        state["predictor"] = None
    try:
        state["index"] = Index.charger(s.index_dir)
    except FileNotFoundError:
        state["index"] = None
    yield
    state.clear()


app = FastAPI(
    title="Olist Delay API",
    version=__version__,
    description="Prédiction du retard et du délai de livraison (Olist), explications SHAP et assistant RAG.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(get_settings().cors_origins),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    stats.record(response.status_code, ms)
    logger.info("%s %s %d %.1f ms", request.method, request.url.path, response.status_code, ms)
    return response


router = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])


def get_embed() -> Embedder:
    return ollama_embed


def get_llm_reponse() -> LLM:
    return ollama_reponse


def get_llm_signalement() -> LLM:
    return ollama_signalement


Role = Annotated[str, Depends(require_api_key)]
Embed = Annotated[Embedder, Depends(get_embed)]
LlmReponse = Annotated[LLM, Depends(get_llm_reponse)]
LlmSignalement = Annotated[LLM, Depends(get_llm_signalement)]


@app.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    return HealthOut(
        status="ok",
        model_loaded=state.get("predictor") is not None,
        index_loaded=state.get("index") is not None,
        version=__version__,
    )


@app.get("/stats")
def get_stats() -> dict:
    return stats.summary()


@router.get("/whoami")
def whoami(role: Role) -> dict:
    """Renvoie le rôle associé à la clé API fournie (permet à l'UI de vérifier la clé)."""
    return {"role": role, "version": __version__}


@router.post("/predict", response_model=PredictionOut)
def predict(order: OrderInput) -> PredictionOut:
    predictor: DelayPredictor | None = state.get("predictor")
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Modèle non chargé : lancez python -m olist_delay.train puis redémarrez l'API",
        )
    payload = order.model_dump()
    result = predictor.predict(payload)
    log_prediction(get_settings().predictions_log, payload, result)
    return PredictionOut(**result)


@router.post("/explain", response_model=ExplicationOut)
def explain(order: OrderInput) -> ExplicationOut:
    """Explique une alerte : base + somme(contributions) = logit (identique à /v1/predict)."""
    predictor: DelayPredictor | None = state.get("predictor")
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Modèle non chargé : lancez python -m olist_delay.train puis redémarrez l'API",
        )
    res = compute_contributions(
        predictor.classifier,
        order.model_dump(),
        priors=predictor.priors,
        threshold=float(predictor.metadata["threshold"]),
    )
    return ExplicationOut(**res)


@router.get("/alerts")
def alerts(
    limit: int = Query(default=50, ge=1, le=500),
    only_alerts: bool = Query(default=True),
) -> list[dict]:
    """Liste des commandes signalées pour la revue quotidienne de 9 h, classées par risque décroissant."""
    return read_recent_alerts(get_settings().predictions_log, limit=limit, only_alerts=only_alerts)


@router.post("/question", response_model=Reponse)
def question(body: QuestionIn, role: Role, embed: Embed, llm: LlmReponse) -> Reponse:
    """Réponse RAG sur les procédures logistiques autorisées pour ce rôle, avec sources vérifiées."""
    index = state.get("index")
    if index is None:
        raise HTTPException(
            status_code=503,
            detail="Index absent : lancez python -m olist_delay.rag.index puis redémarrez l'API",
        )
    return repondre(body.question, index, embed, llm, role=role)


@router.post("/claim", response_model=Signalement)
def claim(body: ClaimIn, llm: LlmSignalement) -> Signalement:
    """Transforme un message libre d'incident logistique en signalement structuré Pydantic."""
    try:
        return extraire_signalement(body.message, llm)
    except ValueError as err:
        raise HTTPException(status_code=502, detail=str(err)) from err


@router.post("/reindex", dependencies=[Depends(require_admin)])
def reindex(embed: Embed) -> dict:
    """Reconstruit l'index RAG depuis corpus/ (réservé au rôle admin)."""
    s = get_settings()
    index = construire_index(s.corpus_dir, embed)
    index.enregistrer(s.index_dir)
    state["index"] = index
    return {"morceaux": len(index.morceaux), "phrases_retirees": index.retirees}


app.include_router(router)
