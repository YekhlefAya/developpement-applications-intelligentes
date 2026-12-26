"""Entraînement des modèles Olist Delay (100 % données réelles, ZERO SMOTE).

Stratégie anti-déséquilibre (sans aucune donnée synthétique) :
1. Découpage strictement chronologique : train (65 %), validation (15 %), test final (20 %).
2. Pondération de la perte (`scale_pos_weight` / `class_weight`) configurable et tracée dans MLflow.
3. Réglage du seuil de décision sur la validation temporelle pour maximiser le rappel
   sous contrainte de précision minimale (cible : rappel >= 40 %, précision >= 10 %).
4. Double tâche : classification (`is_late`) + régression (`delivery_days`, MAE <= 4.0 j)
   + audit d'équité par région brésilienne.

Usage :
    python -m olist_delay.train
    python -m olist_delay.train --model lgbm --scale-pos-weight 3.0
    python -m olist_delay.train --model xgb --scale-pos-weight 3.0
    python -m olist_delay.train --model logreg
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from olist_delay import __version__
from olist_delay.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SEED,
    STATE_TO_REGION,
    get_settings,
)
from olist_delay.data import prepare_dataset, temporal_split
from olist_delay.features import extract_serving_priors
from olist_delay.tracking import log_training_run

DRIFT_MONITORED_FEATURES: tuple[str, ...] = (
    "distance_km",
    "estimated_days",
    "price",
    "freight_value",
    "product_weight_g",
    "market_recent_late_rate_14d",
)

# Variables stationnaires pour la régression du délai (évite le biais saisonnier de mars 2018)
_NON_STATIONARY_REG = {
    "purchase_month",
    "seller_past_orders",
    "route_past_orders",
    "market_recent_late_rate_14d",
}
REGRESSION_NUMERIC_FEATURES: tuple[str, ...] = tuple(
    c for c in NUMERIC_FEATURES if c not in _NON_STATIONARY_REG
)


def _make_tree_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), list(NUMERIC_FEATURES)),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        remainder="drop",
    )


def _make_reg_ohe_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                list(REGRESSION_NUMERIC_FEATURES),
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=25), list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )


def _make_linear_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                list(NUMERIC_FEATURES),
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )


def build_classifier(model_type: str, scale_pos_weight: float) -> Pipeline:
    """Construit le pipeline de classification sans aucune donnée synthétique (zéro SMOTE)."""
    if model_type in ("logreg", "hybrid"):
        cw = "balanced" if scale_pos_weight > 1.0 else None
        return Pipeline([
            ("prep", _make_linear_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, C=0.5, class_weight=cw, random_state=SEED)),
        ])
    if model_type == "xgb":
        import xgboost as xgb

        return Pipeline([
            ("prep", _make_tree_preprocessor()),
            (
                "clf",
                xgb.XGBClassifier(
                    n_estimators=350,
                    learning_rate=0.04,
                    max_depth=5,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    min_child_weight=20,
                    reg_lambda=5.0,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="aucpr",
                    random_state=SEED,
                    n_jobs=-1,
                ),
            ),
        ])
    # Défaut : LightGBM
    return Pipeline([
        ("prep", _make_tree_preprocessor()),
        (
            "clf",
            lgb.LGBMClassifier(
                n_estimators=400,
                learning_rate=0.035,
                num_leaves=31,
                min_child_samples=40,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=5.0,
                scale_pos_weight=scale_pos_weight,
                random_state=SEED,
                n_jobs=-1,
                verbose=-1,
            ),
        ),
    ])


def build_regressor(model_type: str) -> Pipeline:
    """Construit le pipeline de régression du délai de livraison en jours (optimisé MAE)."""
    if model_type == "logreg":
        return Pipeline([
            ("prep", _make_linear_preprocessor()),
            ("reg", Ridge(alpha=10.0)),
        ])
    if model_type == "hybrid":
        return Pipeline([
            ("prep", _make_reg_ohe_preprocessor()),
            (
                "reg",
                lgb.LGBMRegressor(
                    objective="regression_l1",
                    n_estimators=350,
                    learning_rate=0.04,
                    max_depth=6,
                    num_leaves=31,
                    min_child_samples=60,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    reg_lambda=5.0,
                    random_state=SEED,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ])
    if model_type == "xgb":
        import xgboost as xgb

        return Pipeline([
            ("prep", _make_tree_preprocessor()),
            (
                "reg",
                xgb.XGBRegressor(
                    n_estimators=350,
                    learning_rate=0.04,
                    max_depth=6,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective="reg:absoluteerror",
                    random_state=SEED,
                    n_jobs=-1,
                ),
            ),
        ])
    return Pipeline([
        ("prep", _make_tree_preprocessor()),
        (
            "reg",
            lgb.LGBMRegressor(
                objective="regression_l1",
                n_estimators=450,
                learning_rate=0.04,
                num_leaves=45,
                min_child_samples=30,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=3.0,
                random_state=SEED,
                n_jobs=-1,
                verbose=-1,
            ),
        ),
    ])


def select_threshold(
    y_val: np.ndarray,
    proba_val: np.ndarray,
    min_precision: float = 0.14,
    min_recall: float = 0.55,
) -> float:
    """Choisit le seuil sur la validation temporelle : précision maximale à rappel >= min_recall."""
    precisions, recalls, thresholds = precision_recall_curve(y_val, proba_val)
    cands = [
        (float(p), float(r), float(t))
        for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds, strict=True)
        if r >= min_recall and p >= min_precision
    ]
    if cands:
        best_thr = max(cands, key=lambda x: x[0])[2]
    else:
        f1s = np.where(
            (precisions[:-1] + recalls[:-1]) > 0,
            2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1]),
            0.0,
        )
        best_thr = float(thresholds[int(np.argmax(f1s))])
    return round(float(np.clip(best_thr, 0.05, 0.60)), 4)


def evaluate_classification(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    preds = (proba >= threshold).astype(int)
    return {
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "base_rate": round(float(np.mean(y_true)), 4),
        "alert_rate": round(float(np.mean(preds)), 4),
    }


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae_days": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def evaluate_regional_fairness(
    test_df: pd.DataFrame,
    proba: np.ndarray,
    y_pred_days: np.ndarray,
    threshold: float,
) -> dict[str, dict[str, float]]:
    """Audit d'équité par grande région brésilienne (section 8.4 de l'étude de conception)."""
    regions = test_df["customer_state"].map(lambda s: STATE_TO_REGION.get(str(s), "Autre"))
    y_true = test_df["is_late"].to_numpy()
    y_days = test_df["delivery_days"].to_numpy()
    preds = (proba >= threshold).astype(int)

    report: dict[str, dict[str, float]] = {}
    for region in sorted(regions.unique()):
        mask = (regions == region).to_numpy()
        if mask.sum() < 20:
            continue
        sub_y = y_true[mask]
        sub_p = preds[mask]
        sub_proba = proba[mask]
        report[str(region)] = {
            "n_orders": int(mask.sum()),
            "late_rate": round(float(sub_y.mean()), 4),
            "alert_rate": round(float(sub_p.mean()), 4),
            "recall": round(float(recall_score(sub_y, sub_p, zero_division=0)), 4),
            "precision": round(float(precision_score(sub_y, sub_p, zero_division=0)), 4),
            "pr_auc": round(float(average_precision_score(sub_y, sub_proba)), 4) if sub_y.sum() > 0 else 0.0,
            "mae_days": round(float(mean_absolute_error(y_days[mask], y_pred_days[mask])), 3),
        }
    return report


def compute_reference_stats(train_df: pd.DataFrame, proba_train: np.ndarray, threshold: float) -> dict:
    """Statistiques de référence pour la détection de dérive (drift.py) sans embarquer les 96k lignes."""
    features_stats = {}
    for col in DRIFT_MONITORED_FEATURES:
        vals = train_df[col].astype(float)
        features_stats[col] = {
            "mean": round(float(vals.mean()), 4),
            "std": round(float(max(vals.std(), 1e-6)), 4),
        }
    return {
        "n_reference": len(train_df),
        "features": features_stats,
        "reference_late_rate": round(float(train_df["is_late"].mean()), 4),
        "reference_alert_rate": round(float((proba_train >= threshold).mean()), 4),
    }


def train_and_save(
    df: pd.DataFrame,
    model_type: str = "hybrid",
    scale_pos_weight: float = 3.0,
    min_precision_val: float = 0.14,
    threshold_override: float | None = None,
    log_mlflow: bool = True,
) -> dict:
    """Entraîne, évalue sur split temporel strict, sauvegarde les artefacts et journalise MLflow."""
    s = get_settings()
    train_df, val_df, test_df = temporal_split(df)

    X_train, y_train_cls, y_train_reg = (
        train_df[list(ALL_FEATURES)],
        train_df["is_late"].to_numpy(),
        train_df["delivery_days"].to_numpy(),
    )
    X_val, y_val_cls, y_val_reg = (
        val_df[list(ALL_FEATURES)],
        val_df["is_late"].to_numpy(),
        val_df["delivery_days"].to_numpy(),
    )
    X_test, y_test_cls, y_test_reg = (
        test_df[list(ALL_FEATURES)],
        test_df["is_late"].to_numpy(),
        test_df["delivery_days"].to_numpy(),
    )

    # 1. Classification (zéro SMOTE : données 100 % réelles + pondération + réglage du seuil)
    clf = build_classifier(model_type, scale_pos_weight=scale_pos_weight)
    clf.fit(X_train, y_train_cls)
    proba_val = clf.predict_proba(X_val)[:, 1]
    threshold = (
        float(threshold_override)
        if threshold_override is not None
        else select_threshold(y_val_cls, proba_val, min_precision=min_precision_val)
    )

    # Réentraîner le classifieur final sur train + val pour tirer parti des mois les plus récents
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)
    clf_final = build_classifier(model_type, scale_pos_weight=scale_pos_weight)
    clf_final.fit(train_val_df[list(ALL_FEATURES)], train_val_df["is_late"].to_numpy())
    proba_test = clf_final.predict_proba(X_test)[:, 1]

    # 2. Régression (délai réel en jours, optimisée MAE)
    reg_val = build_regressor(model_type)
    reg_val.fit(X_train, y_train_reg)
    pred_val_days = np.clip(reg_val.predict(X_val), 1.0, 210.0)

    reg_final = build_regressor(model_type)
    reg_final.fit(train_val_df[list(ALL_FEATURES)], train_val_df["delivery_days"].to_numpy())
    pred_test_days = np.clip(reg_final.predict(X_test), 1.0, 210.0)

    # 3. Baselines de référence (sans ML)
    const_median = float(np.median(train_val_df["delivery_days"]))
    baseline_mae = round(float(mean_absolute_error(y_test_reg, np.full_like(y_test_reg, const_median))), 3)
    olist_est_mae = round(float(mean_absolute_error(y_test_reg, test_df["estimated_days"].to_numpy())), 3)

    metrics = {
        "model_type": model_type,
        "scale_pos_weight": scale_pos_weight,
        "smote_used": False,
        "threshold": threshold,
        "split": {
            "n_train": len(train_df),
            "n_val": len(val_df),
            "n_test": len(test_df),
            "test_start": str(test_df["order_purchase_timestamp"].min()),
            "test_end": str(test_df["order_purchase_timestamp"].max()),
        },
        "classification_val": evaluate_classification(y_val_cls, proba_val, threshold),
        "classification_test": evaluate_classification(y_test_cls, proba_test, threshold),
        "regression_val": evaluate_regression(y_val_reg, pred_val_days),
        "regression_test": evaluate_regression(y_test_reg, pred_test_days),
        "baselines_test": {
            "constant_median_mae_days": baseline_mae,
            "olist_estimated_date_mae_days": olist_est_mae,
            "always_on_time_recall": 0.0,
            "always_on_time_accuracy": round(float(1.0 - y_test_cls.mean()), 4),
        },
        "regional_fairness_test": evaluate_regional_fairness(test_df, proba_test, pred_test_days, threshold),
    }

    # 4. Sauvegarde des artefacts dans models/
    s.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf_final, s.classifier_path)
    joblib.dump(reg_final, s.regressor_path)

    priors = extract_serving_priors(train_val_df)
    s.priors_path.write_text(json.dumps(priors, ensure_ascii=False, indent=2), encoding="utf-8")

    proba_tv = clf_final.predict_proba(train_val_df[list(ALL_FEATURES)])[:, 1]
    ref_stats = compute_reference_stats(train_val_df, proba_tv, threshold)
    s.reference_stats_path.write_text(json.dumps(ref_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    model_info = {
        "version": __version__,
        "model_type": model_type,
        "trained_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "threshold": threshold,
        "scale_pos_weight": scale_pos_weight,
        "smote_used": False,
        "features": list(ALL_FEATURES),
    }
    s.metadata_path.write_text(json.dumps(model_info, ensure_ascii=False, indent=2), encoding="utf-8")
    s.metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    if log_mlflow:
        flat_metrics = {
            "test_pr_auc": metrics["classification_test"]["pr_auc"],
            "test_roc_auc": metrics["classification_test"]["roc_auc"],
            "test_recall": metrics["classification_test"]["recall"],
            "test_precision": metrics["classification_test"]["precision"],
            "test_f1": metrics["classification_test"]["f1"],
            "val_pr_auc": metrics["classification_val"]["pr_auc"],
            "test_mae_days": metrics["regression_test"]["mae_days"],
            "test_r2": metrics["regression_test"]["r2"],
            "baseline_mae_days": baseline_mae,
        }
        run_id = log_training_run(
            params={
                "model_type": model_type,
                "scale_pos_weight": scale_pos_weight,
                "min_precision_val": min_precision_val,
                "threshold": threshold,
            },
            metrics=flat_metrics,
            data_path=s.processed_path if s.processed_path.exists() else None,
            artifacts_dir=s.models_dir,
        )
        metrics["mlflow_run_id"] = run_id

    return metrics


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m olist_delay.train")
    p.add_argument("--model", choices=["hybrid", "lgbm", "xgb", "logreg"], default="hybrid")
    p.add_argument("--scale-pos-weight", type=float, default=3.0)
    p.add_argument("--min-precision-val", type=float, default=0.14)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--no-mlflow", action="store_true")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)

    s = get_settings()
    if s.processed_path.exists():
        df = pd.read_parquet(s.processed_path)
    else:
        df = prepare_dataset(s.raw_dir, s.processed_path)

    metrics = train_and_save(
        df,
        model_type=args.model,
        scale_pos_weight=args.scale_pos_weight,
        min_precision_val=args.min_precision_val,
        threshold_override=args.threshold,
        log_mlflow=not args.no_mlflow,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
