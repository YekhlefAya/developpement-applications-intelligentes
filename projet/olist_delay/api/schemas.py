"""Schémas Pydantic d'entrée et de sortie de l'API Olist Delay (validation stricte)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

BrazilState = Literal[
    "AC", "AL", "AM", "AP", "BA", "CE", "DF", "ES", "GO",
    "MA", "MG", "MS", "MT", "PA", "PB", "PE", "PI", "PR",
    "RJ", "RN", "RO", "RR", "RS", "SC", "SE", "SP", "TO",
]


class OrderInput(BaseModel):
    """Variables strictement connues à l'achat pour une commande Olist (zéro colonne post-achat)."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "price": 149.9,
                    "freight_value": 24.5,
                    "n_items": 1,
                    "n_sellers": 1,
                    "product_weight_g": 1200.0,
                    "product_volume_cm3": 4500.0,
                    "estimated_days": 14.0,
                    "shipping_limit_days": 5.0,
                    "distance_km": 1850.0,
                    "seller_state": "SP",
                    "customer_state": "BA",
                    "product_category_name": "cama_mesa_banho",
                    "same_city": False,
                    "purchase_timestamp": "2018-07-10T15:30:00",
                    "seller_orders_7d": 6.0,
                    "seller_orders_30d": 22.0,
                }
            ]
        },
    )

    price: float = Field(gt=0, le=50_000, description="Prix total des articles (R$)")
    freight_value: float = Field(ge=0, le=5_000, description="Frais de port (R$)")
    n_items: int = Field(default=1, ge=1, le=50)
    n_sellers: int = Field(default=1, ge=1, le=20)
    product_weight_g: float = Field(default=800.0, ge=1, le=100_000)
    product_volume_cm3: float = Field(default=3500.0, ge=1, le=1_000_000)
    estimated_days: float = Field(ge=1, le=180, description="Délai promis par la marketplace (jours)")
    shipping_limit_days: float = Field(default=5.0, ge=0.5, le=60)
    distance_km: float | None = Field(default=None, ge=0, le=6_000)
    seller_state: BrazilState
    customer_state: BrazilState
    product_category_name: str = Field(default="unknown", min_length=1, max_length=80)
    same_city: bool = False
    purchase_timestamp: str | None = Field(default=None, max_length=40)
    seller_past_orders: float = Field(default=20.0, ge=0, le=50_000)
    seller_past_late_rate: float = Field(default=0.068, ge=0.0, le=1.0)
    seller_orders_7d: float = Field(default=3.0, ge=0, le=5_000)
    seller_orders_30d: float = Field(default=12.0, ge=0, le=20_000)
    market_recent_late_rate_14d: float | None = Field(default=None, ge=0.0, le=1.0)


class ShapFactor(BaseModel):
    feature: str
    label: str
    value: Any
    impact: float
    direction: Literal["augmente_risque", "reduit_risque"]


class ContributionItem(BaseModel):
    feature: str
    label: str
    value: Any
    contribution: float
    direction: Literal["augmente_risque", "reduit_risque"]


class ExplicationOut(BaseModel):
    base: float
    logit: float
    probabilite: float = Field(ge=0.0, le=1.0)
    seuil: float
    alerte: bool
    contributions: list[ContributionItem]


class PredictionOut(BaseModel):
    late_probability: float = Field(ge=0.0, le=1.0)
    is_late: bool
    risk_level: Literal["faible", "modere", "eleve"]
    threshold: float
    predicted_delivery_days: float
    distance_km: float
    shap_factors: list[ShapFactor]
    model_version: str
    model_type: str


class HealthOut(BaseModel):
    status: str
    model_loaded: bool
    index_loaded: bool
    version: str


class QuestionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=3, max_length=500, description="Question sur les procédures logistiques")


class ClaimIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=3, max_length=1000, description="Signalement logistique en texte libre")
