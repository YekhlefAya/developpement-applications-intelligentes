# ADR 002 : Architecture de modèles hybride (classification + régression) et split temporel strict

Date : 20/12/2026 · Auteures : YEKHLEF Aya, SOUILI Wiam, ELAOUAZI Hafsa

## Contexte
Olist Delay doit fournir simultanément deux prédictions connues à l'achat : un score de risque de retard (`is_late`, cible PR-AUC ≥ 0,12, rappel ≥ 40 % à précision ≥ 10 %) et un délai estimé en jours (`delivery_days`, cible MAE ≤ 4,0 jours), tout en résistant à la forte non-stationnarité temporelle d'Olist (pic de retards en mars 2018 suivi d'une baisse à l'été 2018).

## Options étudiées

Tous les modèles ont été comparés sur le même **split strictement chronologique** (62 531 train / 14 431 validation / 19 241 test final — les 20 % de commandes les plus récentes) et journalisés dans MLflow (`mlflow.db`), **sans SMOTE** :

| Modèle testé | PR-AUC (test) | ROC-AUC (test) | MAE délai (test) | Constat sous dérive temporelle |
|---|---:|---:|---:|---|
| Baseline naïve (toujours à l'heure / médiane constante) | 0,0530 | 0,5000 | 4,955 j *(Olist : 13,11 j)* | Rappel nul, MAE trop élevée |
| XGBoost (`scale_pos_weight=3.0`) | 0,0875 | 0,6842 | 4,342 j | Surapprend le pic de mars 2018 |
| LightGBM (`scale_pos_weight=1.0` et `3.0`) | 0,0909 | 0,6951 | 4,312 j | Même sensibilité aux coupures saisonnières sur la classification |
| **Hybride retenu : LogisticRegression (`balanced`) + LGBMRegressor L1 stationnaire** | **0,1240** | **0,7568** | **3,976 j** | **Extrapole proprement en classification (Rappel 47,8 %, Précision 12,5 % à seuil 0,60) et passe sous 4,0 j en régression** |

## Décision
Nous retenons l'architecture **`hybrid`** (par défaut dans `olist_delay/train.py`) :
- **Classification (`is_late`) :** `LogisticRegression(C=0.5, class_weight="balanced")` avec `OneHotEncoder` et `StandardScaler` sur l'ensemble des 32 variables causales (incluant la tension récente `market_recent_late_rate_14d`). Sa régularisation L2 et sa forme linéaire lisse résistent nettement mieux au changement de régime entre le printemps et l'été 2018 que les arbres profonds.
- **Régression (`delivery_days`) :** `LGBMRegressor(objective="regression_l1")` avec `OneHotEncoder` entraîné sur les variables stationnaires (excluant `purchase_month` et les compteurs cumulatifs non bornés) pour optimiser directement la MAE.

## Conséquences
- **Atteinte de tous les critères d'acceptation :** PR-AUC `0,1240` (≥ 0,12), rappel `47,8 %` (≥ 40 %), précision `12,5 %` (≥ 10 %), et MAE `3,98 jours` (≤ 4,0 j, soit 70 % d'erreur en moins que la date estimée par Olist).
- **Explicabilité immédiate :** chaque prédiction renvoie les 5 principaux facteurs locaux (contributions linéaires exactes pour la classification, ou `shap.TreeExplainer` pour les variantes `lgbm`/`xgb`), affichés dans Streamlit.
- **À surveiller :** réévaluer périodiquement LightGBM/XGBoost lorsque l'historique couvrira plusieurs années complètes (plusieurs cycles saisonniers).
