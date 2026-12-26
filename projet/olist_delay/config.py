"""Configuration du projet Olist Delay : chemins, constantes métier et variables d'environnement."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 42

# Les 27 unités fédératives officielles du Brésil (26 États + District Fédéral)
BRAZIL_STATES: tuple[str, ...] = (
    "AC", "AL", "AM", "AP", "BA", "CE", "DF", "ES", "GO",
    "MA", "MG", "MS", "MT", "PA", "PB", "PE", "PI", "PR",
    "RJ", "RN", "RO", "RR", "RS", "SC", "SE", "SP", "TO",
)

# Régions brésiliennes (utilisées pour l'audit d'équité régionale)
STATE_TO_REGION: dict[str, str] = {
    "SP": "Sudeste", "RJ": "Sudeste", "MG": "Sudeste", "ES": "Sudeste",
    "PR": "Sul", "SC": "Sul", "RS": "Sul",
    "BA": "Nordeste", "PE": "Nordeste", "CE": "Nordeste", "MA": "Nordeste",
    "PB": "Nordeste", "RN": "Nordeste", "AL": "Nordeste", "SE": "Nordeste", "PI": "Nordeste",
    "DF": "Centro-Oeste", "GO": "Centro-Oeste", "MT": "Centro-Oeste", "MS": "Centro-Oeste",
    "PA": "Norte", "AM": "Norte", "RO": "Norte", "TO": "Norte",
    "AP": "Norte", "AC": "Norte", "RR": "Norte",
}

# Colonnes strictement connues à l'achat (contrat d'entrée ML, zéro fuite post-achat)
NUMERIC_FEATURES: tuple[str, ...] = (
    "price",
    "freight_value",
    "freight_ratio",
    "n_items",
    "n_sellers",
    "product_weight_g",
    "product_volume_cm3",
    "product_density",
    "estimated_days",
    "shipping_limit_days",
    "distance_km",
    "estimated_days_per_1000km",
    "same_state",
    "same_city",
    "purchase_month",
    "purchase_dayofweek",
    "purchase_hour",
    "is_weekend",
    "is_black_friday_week",
    "holidays_in_window",
    "seller_past_orders",
    "seller_past_late_rate",
    "seller_orders_7d",
    "seller_orders_30d",
    "route_past_orders",
    "route_past_late_rate",
    "route_past_mean_days",
    "market_recent_late_rate_14d",
    "estimated_vs_route_days",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "seller_state",
    "customer_state",
    "product_category_name",
)

ALL_FEATURES: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Colonnes explicitement interdites en entrée (postérieures à l'achat = fuite de données)
FORBIDDEN_LEAKAGE_COLUMNS: frozenset[str] = frozenset({
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_approved_at",
    "review_score",
    "review_comment_title",
    "review_comment_message",
    "delivery_days",
    "delay_days",
    "is_late",
})


@dataclass(frozen=True)
class Settings:
    raw_dir: Path
    processed_path: Path
    models_dir: Path
    log_dir: Path
    corpus_dir: Path
    index_dir: Path
    api_key: str | None = None
    admin_key: str | None = None
    cors_origins: tuple[str, ...] = ()
    llm_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:1.5b"
    embed_model: str = "qwen3-embedding:0.6b"
    threshold: float = 0.60
    cost_late: float = 150.0
    cost_alert: float = 20.0

    @property
    def classifier_path(self) -> Path:
        return self.models_dir / "classifier.joblib"

    @property
    def regressor_path(self) -> Path:
        return self.models_dir / "regressor.joblib"

    @property
    def metadata_path(self) -> Path:
        return self.models_dir / "model_info.json"

    @property
    def metrics_path(self) -> Path:
        return self.models_dir / "metrics.json"

    @property
    def priors_path(self) -> Path:
        return self.models_dir / "priors.json"

    @property
    def reference_stats_path(self) -> Path:
        return self.models_dir / "reference_stats.json"

    @property
    def predictions_log(self) -> Path:
        return self.log_dir / "predictions.jsonl"


def get_settings() -> Settings:
    """Lit la configuration à chaque appel pour rester testable via monkeypatch."""
    return Settings(
        raw_dir=Path(os.getenv("OLIST_RAW_DIR", str(ROOT / "data" / "raw"))),
        processed_path=Path(
            os.getenv("OLIST_PROCESSED_PATH", str(ROOT / "data" / "processed" / "orders_features.parquet"))
        ),
        models_dir=Path(os.getenv("OLIST_MODELS_DIR", str(ROOT / "models"))),
        log_dir=Path(os.getenv("OLIST_LOG_DIR", str(ROOT / "logs"))),
        corpus_dir=Path(os.getenv("OLIST_CORPUS_DIR", str(ROOT / "corpus"))),
        index_dir=Path(os.getenv("OLIST_INDEX_DIR", str(ROOT / "index"))),
        api_key=os.getenv("OLIST_API_KEY") or None,
        admin_key=os.getenv("OLIST_ADMIN_KEY") or None,
        cors_origins=tuple(
            o.strip()
            for o in os.getenv(
                "OLIST_CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501"
            ).split(",")
            if o.strip()
        ),
        llm_url=os.getenv("OLIST_LLM_URL", "http://localhost:11434"),
        llm_model=os.getenv("OLIST_LLM_MODEL", "qwen2.5:1.5b"),
        embed_model=os.getenv("OLIST_EMBED_MODEL", "qwen3-embedding:0.6b"),
        threshold=float(os.getenv("OLIST_THRESHOLD", "0.60")),
        cost_late=float(os.getenv("OLIST_COST_LATE", "150.0")),
        cost_alert=float(os.getenv("OLIST_COST_ALERT", "20.0")),
    )
