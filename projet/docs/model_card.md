# Fiche du modèle — Olist Logistique (`olist-delay`)

- **Version :** `1.0.0`
- **Date :** 2026-12-26
- **Équipe :** YEKHLEF Aya, SOUILI Wiam, ELAOUAZI Hafsa
- **Type de modèle :** Architecture hybride (`hybrid`)
  - **Classification (`is_late`)** : `LogisticRegression(C=0.5, class_weight="balanced")` avec standardisation numérique et encodage One-Hot des variables catégorielles (zéro SMOTE).
  - **Régression (`delivery_days`)** : `LGBMRegressor(objective="regression_l1")` sur variables stationnaires.
- **Seuil utilisé : 0,60** (choisi par minimisation du coût métier, voir [ADR 004](adr/004-seuil-par-le-cout.md)).

---

## 1. Rôle et périmètre d'utilisation

Le modèle estime, **dès la validation d'achat** (avant toute expédition), deux grandeurs pour chaque commande e-commerce Olist :
1. La **probabilité de retard** par rapport à la date promise au client, afin de prioriser les commandes à examiner lors de la revue logistique quotidienne de 9 h.
2. Le **délai réel probable de livraison** (en jours), accompagné des principaux facteurs explicatifs (`POST /v1/explain`).

**Hors périmètre :** le modèle ne remplace pas la décision humaine. Il produit des recommandations vérifiées par l'équipe opérationnelle (aucune annulation ni pénalité vendeur automatique).

---

## 2. Données d'entraînement et d'évaluation

- **Source :** dataset public réel Kaggle *Brazilian E-Commerce Public Dataset by Olist* (`olistbr/brazilian-ecommerce`, 9 tables relationnelles jointes sans fuite temporelle).
- **Volume :** **96 203 commandes réelles livrées** (septembre 2016 – août 2018), **0 % de données synthétiques** (`smote_used = false`, voir [ADR 001](adr/001-traitement-desequilibre-sans-smote.md)).
- **Variables d'entrée :** 32 variables strictement connues à l'instant de l'achat (distance géodésique Haversine, colis, prix/frais, jours fériés brésiliens 2016–2019, charge vendeur 7 j / 30 j et historiques strictement causaux). Toutes les colonnes postérieures à l'achat (`order_delivered_*`, `review_score`, etc.) sont explicitement interdites.
- **Découpage temporel strict :**
  - Entraînement : 62 531 commandes (65 %)
  - Validation temporelle : 14 431 commandes (15 %)
  - Test final futur : **19 241 commandes** (20 %, du 27 mai au 29 août 2018 ; taux de retard : 5,3 %).

---

## 3. Performances mesurées (jeu de test temporel)

### Classification (`is_late`) au seuil `0,60`

| Indicateur | Modèle `olist-delay 1.0.0` | Baseline « jamais d'alerte » | Critère d'acceptation |
|---|---:|---:|---:|
| **PR-AUC (Average Precision)** | **0,124** | 0,053 | $\ge 0{,}12$ |
| **ROC-AUC** | **0,757** | 0,500 | — |
| **Rappel (retards anticipés)** | **47,8 %** (488 / 1 020) | 0,0 % | $\ge 40\ \%$ |
| **Précision des alertes** | **12,5 %** | 0,0 % | $\ge 10\ \%$ |
| **F1-score** | **0,198** | 0,000 | — |
| **Coût métier (150 R$ / FN, 20 R$ / FP)** | **148 020 R$** | 153 000 R$ | Coût minimal |

### Régression (`delivery_days`)

| Indicateur | Modèle `olist-delay 1.0.0` | Médiane constante | Date estimée Olist | Critère d'acceptation |
|---|---:|---:|---:|---:|
| **MAE (erreur moyenne absolue)** | **3,976 jours** | 4,955 jours | 13,106 jours | $\le 4{,}0\text{ jours}$ |

---

## 4. Équité régionale (test temporel)

| Région | Commandes | Taux de retard | Taux d'alerte | Rappel | Précision | MAE (jours) |
|---|---:|---:|---:|---:|---:|---:|
| Sudeste | 13 588 | 6,0 % | 15,8 % | 45,1 % | 17,1 % | 3,29 |
| Sul | 2 528 | 2,5 % | 18,0 % | 31,3 % | 4,4 % | 4,72 |
| Nordeste | 1 711 | 5,2 % | 56,5 % | 77,5 % | 7,1 % | 7,04 |
| Centro-Oeste | 1 101 | 4,1 % | 16,5 % | 51,1 % | 12,6 % | 4,84 |
| Norte | 313 | 2,9 % | 47,3 % | 100,0 % | 6,1 % | 8,23 |

**Observation :** les régions éloignées (Nordeste, Norte) présentent un rappel élevé (77,5 % à 100 %), mais un taux d'alerte plus élevé (47 % à 56 %) et une MAE plus forte (7 à 8 j) dus à la variabilité réelle des trajets longue distance. Un ré-étalonnage régional est identifié comme piste d'évolution.

---

## 5. Ce que le modèle sait faire — et ses limites

### Ce qu'il sait faire
- Repérer dès l'achat près d'un retard sur deux sur une période future inédite, tout en réduisant le coût d'erreur par rapport à l'absence d'alerte, au seuil 0,50 et au meilleur F1.
- Fournir une explication locale **exacte** sur l'échelle du logit (`base + somme(contributions) = logit`) pour chaque alerte.
- Améliorer la prévision de délai de plus de 9 jours de MAE par rapport à la date promise initiale d'Olist.

### Ce qu'il ne sait pas faire (limites connues)
- **Événements imprévus post-achat** : grèves nationales soudaines (ex. grève Correios de mars 2018), intempéries extrêmes ou perte physique d'un colis en centre de tri ne sont pas visibles à l'achat.
- **Explication ≠ cause physique** : les contributions expliquent comment le modèle combine les variables d'entrée, pas la cause matérielle réelle d'un retard sur la route.
- **Probabilités non calibrées en absolu** : en raison de `class_weight="balanced"`, le score de sortie est un indice de risque ordonné (seuil optimal `0,60`) et non une fréquence empirique directe.
- **Périmètre géographique et temporel** : entraîné sur les livraisons brésiliennes 2016–2018 ; un changement structurel de réseau transporteur nécessite un ré-entraînement déclenché par `olist_delay/drift.py`.

---

## 6. Surveillance, sécurité et maintenance

- **Dérive (drift) :** suivi automatique de 6 variables clés via `olist_delay/drift.py` (z-score > 1,0 par rapport aux statistiques de référence).
- **Journalisation sans PII :** `logs/predictions.jsonl` exclut identifiants clients, adresses et coordonnées.
- **Sécurité :** authentification `X-API-Key` en temps constant, séparation des rôles (`operateur` / `admin`), et audit sécurité documenté dans [audit_securite_M7.md](audit_securite_M7.md).
