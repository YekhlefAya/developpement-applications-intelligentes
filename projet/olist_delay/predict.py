"""Chargement des modèles entraînés, prédiction et explications locales SHAP."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import shap

from olist_delay.config import ALL_FEATURES, Settings, get_settings
from olist_delay.features import build_single_order_features

FEATURE_LABELS_FR: dict[str, str] = {
    "price": "Prix total (R$)",
    "freight_value": "Frais de port (R$)",
    "freight_ratio": "Ratio frais / prix",
    "n_items": "Nombre d'articles",
    "n_sellers": "Nombre de vendeurs",
    "product_weight_g": "Poids du colis (g)",
    "product_volume_cm3": "Volume du colis (cm³)",
    "product_density": "Densité du colis",
    "estimated_days": "Délai promis par Olist (j)",
    "shipping_limit_days": "Délai limite vendeur (j)",
    "distance_km": "Distance vendeur–client (km)",
    "estimated_days_per_1000km": "Marge promise / 1 000 km",
    "same_state": "Même État (vendeur/client)",
    "same_city": "Même ville",
    "purchase_month": "Mois d'achat",
    "purchase_dayofweek": "Jour de la semaine",
    "purchase_hour": "Heure d'achat",
    "is_weekend": "Achat en week-end",
    "is_black_friday_week": "Semaine Black Friday",
    "holidays_in_window": "Jours fériés brésiliens dans le délai",
    "seller_past_orders": "Historique commandes vendeur",
    "seller_past_late_rate": "Taux de retard passé du vendeur",
    "seller_orders_7d": "Charge vendeur (7 derniers jours)",
    "seller_orders_30d": "Charge vendeur (30 derniers jours)",
    "route_past_orders": "Historique commandes sur la route",
    "route_past_late_rate": "Taux de retard historique de la route",
    "route_past_mean_days": "Délai moyen historique de la route (j)",
    "market_recent_late_rate_14d": "Tension récente marketplace (14 j)",
    "estimated_vs_route_days": "Marge promise vs délai réel route (j)",
    "seller_state": "État du vendeur",
    "customer_state": "État du client",
    "product_category_name": "Catégorie produit",
}


@dataclass
class DelayPredictor:
    classifier: Any
    regressor: Any
    metadata: dict
    priors: dict
    _explainer: Any = field(default=None, init=False, repr=False)

    @classmethod
    def load(cls, settings: Settings | None = None) -> DelayPredictor:
        s = settings or get_settings()
        if not s.classifier_path.exists() or not s.regressor_path.exists():
            raise FileNotFoundError(
                f"Modèles absents dans {s.models_dir} : lancez python -m olist_delay.train"
            )
        clf = joblib.load(s.classifier_path)
        reg = joblib.load(s.regressor_path)
        meta = json.loads(s.metadata_path.read_text(encoding="utf-8"))
        priors = json.loads(s.priors_path.read_text(encoding="utf-8"))
        return cls(classifier=clf, regressor=reg, metadata=meta, priors=priors)

    def _explain_top_factors(self, X_row, top_n: int = 5) -> list[dict]:
        """Calcule les top_n facteurs SHAP locaux expliquant la prédiction de retard."""
        clf_step = self.classifier.named_steps["clf"]
        prep_step = self.classifier.named_steps["prep"]
        X_trans = prep_step.transform(X_row)

        if self.metadata.get("model_type") in ("lgbm", "xgb"):
            if self._explainer is None:
                self._explainer = shap.TreeExplainer(clf_step)
            sv = self._explainer.shap_values(X_trans)
            if isinstance(sv, list):
                values = np.asarray(sv[1])[0]
            elif np.asarray(sv).ndim == 3:
                values = np.asarray(sv)[0, :, 1]
            else:
                values = np.asarray(sv)[0]
            feature_names = list(ALL_FEATURES)
        else:
            # Régression logistique : contribution linéaire directe (coef * x)
            arr = X_trans.toarray()[0] if hasattr(X_trans, "toarray") else np.asarray(X_trans)[0]
            values = arr * clf_step.coef_[0]
            feature_names = list(prep_step.get_feature_names_out())

        order = np.argsort(np.abs(values))[::-1][:top_n]
        factors = []
        for idx in order:
            raw_name = str(feature_names[idx]).replace("num__", "").replace("cat__", "")
            impact = round(float(values[idx]), 4)
            raw_val = X_row.iloc[0][raw_name] if raw_name in X_row.columns else None
            if isinstance(raw_val, (np.floating, float)):
                val_display: Any = round(float(raw_val), 2)
            elif isinstance(raw_val, (np.integer, int)):
                val_display = int(raw_val)
            else:
                val_display = str(raw_val) if raw_val is not None else ""
            factors.append({
                "feature": raw_name,
                "label": FEATURE_LABELS_FR.get(raw_name, raw_name),
                "value": val_display,
                "impact": impact,
                "direction": "augmente_risque" if impact >= 0 else "reduit_risque",
            })
        return factors

    def predict(self, order: dict, include_shap: bool = True) -> dict:
        """Prédit le risque de retard, le délai en jours et les facteurs SHAP pour une commande."""
        X_row = build_single_order_features(order, self.priors)
        prob = float(self.classifier.predict_proba(X_row)[0, 1])
        days = float(np.clip(self.regressor.predict(X_row)[0], 1.0, 210.0))
        thr = float(self.metadata["threshold"])
        is_late = prob >= thr

        if prob >= min(max(thr + 0.15, 0.70), 0.90):
            risk_level = "eleve"
        elif is_late:
            risk_level = "modere"
        else:
            risk_level = "faible"

        return {
            "late_probability": round(prob, 4),
            "is_late": bool(is_late),
            "risk_level": risk_level,
            "threshold": thr,
            "predicted_delivery_days": round(days, 1),
            "distance_km": round(float(X_row.iloc[0]["distance_km"]), 1),
            "shap_factors": self._explain_top_factors(X_row) if include_shap else [],
            "model_version": str(self.metadata.get("version", "0.1.0")),
            "model_type": str(self.metadata.get("model_type", "lgbm")),
        }
