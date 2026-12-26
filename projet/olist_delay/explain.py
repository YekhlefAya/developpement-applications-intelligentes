"""Explication globale et locale des alertes (Séance 12 — TP10 Sprint 2).

Pour notre classifieur linéaire sur variables standardisées (`hybrid` / `logreg`),
la décomposition sur l'échelle du logit est exacte :
    logit = base (intercept) + somme(contributions)
    probabilité = 1 / (1 + exp(-logit))

Les contributions encodées par OneHotEncoder sont regroupées par variable métier d'origine
tout en conservant l'égalité exacte `base + somme(contributions) == logit`.

Usage :
    python -m olist_delay.explain
"""
from __future__ import annotations

import json
import math
import sys
from typing import Any

import numpy as np
import pandas as pd

from olist_delay.config import ALL_FEATURES, CATEGORICAL_FEATURES, get_settings
from olist_delay.features import build_single_order_features
from olist_delay.predict import FEATURE_LABELS_FR, DelayPredictor


def _map_encoded_name_to_feature(encoded_name: str) -> str:
    """Associe un nom de colonne issu du ColumnTransformer à sa variable d'origine."""
    clean = encoded_name.replace("num__", "").replace("cat__", "")
    if clean in ALL_FEATURES:
        return clean
    for cat in CATEGORICAL_FEATURES:
        if clean.startswith(f"{cat}_"):
            return cat
    return clean


def importance_globale(classifier: Any) -> dict[str, float]:
    """Importance globale de chaque variable (effet sur le logit pour LogisticRegression)."""
    clf_step = classifier.named_steps["clf"]
    prep_step = classifier.named_steps["prep"]

    if hasattr(clf_step, "coef_"):
        coefs = np.asarray(clf_step.coef_[0], dtype=float)
        feat_names = [str(n) for n in prep_step.get_feature_names_out()]
        grouped: dict[str, list[float]] = {}
        for name, coef in zip(feat_names, coefs, strict=True):
            orig = _map_encoded_name_to_feature(name)
            grouped.setdefault(orig, []).append(float(coef))
        # Numérique : coefficient signé exact ; catégorielle OHE : coefficient d'amplitude maximale
        scores = {
            feat: round(max(vals, key=abs), 4)
            for feat, vals in grouped.items()
        }
    elif hasattr(clf_step, "feature_importances_"):
        imps = np.asarray(clf_step.feature_importances_, dtype=float)
        scores = {
            feat: round(float(val), 4)
            for feat, val in zip(ALL_FEATURES, imps, strict=False)
        }
    else:
        raise TypeError("Type de classifieur non supporté pour l'importance globale")

    return dict(sorted(scores.items(), key=lambda kv: abs(kv[1]), reverse=True))


def _format_display_value(raw_val: Any) -> Any:
    if isinstance(raw_val, (np.floating, float)):
        return round(float(raw_val), 3)
    if isinstance(raw_val, (np.integer, int)):
        return int(raw_val)
    return str(raw_val) if raw_val is not None else ""


def contributions(
    classifier: Any,
    order: dict | pd.DataFrame,
    priors: dict | None = None,
    threshold: float = 0.60,
) -> dict[str, Any]:
    """Calcule la décomposition exacte logit = base + somme(contributions) pour une commande."""
    if isinstance(order, pd.DataFrame):
        X_row = order
    else:
        X_row = build_single_order_features(order, priors or {})

    clf_step = classifier.named_steps["clf"]
    prep_step = classifier.named_steps["prep"]
    X_trans = prep_step.transform(X_row)

    if hasattr(clf_step, "coef_"):
        arr = X_trans.toarray()[0] if hasattr(X_trans, "toarray") else np.asarray(X_trans)[0]
        raw_values = np.asarray(arr, dtype=float) * np.asarray(clf_step.coef_[0], dtype=float)
        base = float(clf_step.intercept_[0])
        feat_names = [str(n) for n in prep_step.get_feature_names_out()]

        grouped: dict[str, float] = {}
        for name, contrib in zip(feat_names, raw_values, strict=True):
            orig = _map_encoded_name_to_feature(name)
            grouped[orig] = grouped.get(orig, 0.0) + float(contrib)

        logit = base + sum(grouped.values())
        prob = 1.0 / (1.0 + math.exp(-max(min(logit, 500.0), -500.0)))
    else:
        import shap

        explainer = shap.TreeExplainer(clf_step)
        sv = explainer.shap_values(X_trans)
        if isinstance(sv, list):
            vals = np.asarray(sv[1])[0]
            base = float(np.asarray(explainer.expected_value).ravel()[-1])
        elif np.asarray(sv).ndim == 3:
            vals = np.asarray(sv)[0, :, 1]
            base = float(np.asarray(explainer.expected_value).ravel()[-1])
        else:
            vals = np.asarray(sv)[0]
            base = float(np.asarray(explainer.expected_value).ravel()[-1])
        grouped = {feat: float(v) for feat, v in zip(ALL_FEATURES, vals, strict=True)}
        logit = base + sum(grouped.values())
        prob = float(classifier.predict_proba(X_row)[0, 1])

    items = []
    for feat, val in sorted(grouped.items(), key=lambda kv: abs(kv[1]), reverse=True):
        raw_val = X_row.iloc[0][feat] if feat in X_row.columns else None
        items.append({
            "feature": feat,
            "label": FEATURE_LABELS_FR.get(feat, feat),
            "value": _format_display_value(raw_val),
            "contribution": round(val, 6),
            "direction": "augmente_risque" if val >= 0 else "reduit_risque",
        })

    return {
        "base": round(base, 6),
        "logit": round(logit, 6),
        "probabilite": round(prob, 4),
        "seuil": float(threshold),
        "alerte": bool(prob >= threshold),
        "contributions": items,
    }


def main() -> int:
    s = get_settings()
    predictor = DelayPredictor.load(s)

    print("=== Importance globale (top 10 variables, effet sur le logit) ===")
    imp = importance_globale(predictor.classifier)
    for feat, val in list(imp.items())[:10]:
        print(f"  {FEATURE_LABELS_FR.get(feat, feat):<42} : {val:+.4f}")

    exemple = {
        "price": 320.0,
        "freight_value": 54.0,
        "product_weight_g": 6500.0,
        "product_volume_cm3": 35000.0,
        "estimated_days": 15.0,
        "shipping_limit_days": 3.0,
        "seller_state": "SP",
        "customer_state": "CE",
        "product_category_name": "moveis_decoracao",
        "same_city": False,
        "seller_orders_7d": 42.0,
        "seller_past_late_rate": 0.22,
    }
    exp = contributions(
        predictor.classifier,
        exemple,
        priors=predictor.priors,
        threshold=float(predictor.metadata["threshold"]),
    )
    somme_c = sum(item["contribution"] for item in exp["contributions"])
    print("\n=== Explication locale (commande SP -> CE en pic d'activité) ===")
    print(f"  base (intercept)      = {exp['base']:+.4f}")
    print(f"  somme(contributions)  = {somme_c:+.4f}")
    print(f"  logit                 = {exp['logit']:+.4f}  -> probabilité = {exp['probabilite']:.4f}")
    print(f"  seuil = {exp['seuil']:.2f}  -> alerte = {exp['alerte']}")
    print("  Top 5 facteurs :")
    for item in exp["contributions"][:5]:
        print(f"    {item['label']:<42} ({item['value']}) : {item['contribution']:+.4f}")
    resume = {k: v for k, v in exp.items() if k != "contributions"}
    print("\nJSON résumé :", json.dumps(resume, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
