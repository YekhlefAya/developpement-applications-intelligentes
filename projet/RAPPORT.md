# Rapport Final de Projet — Olist Logistique (`olist-delay` v1.0.0)

**Module :** Développement et déploiement d'applications intelligentes (5ᵉ année)  
**Équipe :** YEKHLEF Aya · SOUILI Wiam · ELAOUAZI Hafsa  
**Version livrée :** `1.0.0` (tag `v1.0`)  
**Date :** 26 décembre 2026  

---

## 1. Objectif métier

Chaque commande e-commerce livrée en retard dégrade fortement la satisfaction client (avis 1 étoile, réclamations SAV, perte de rétention). **Olist Logistique** anticipe dès la validation d'achat :
1. **La probabilité de retard** par rapport à la date promise au client, pour prioriser la revue opérationnelle quotidienne de 9 h.
2. **Le délai réel estimé** (en jours) et les **facteurs explicatifs locaux** (`POST /v1/explain`).
3. **L'assistance aux procédures internes** et la **qualification d'incidents** via un assistant RAG local sécurisé (Ollama).

**Principe fondamental :** l'application **recommande**, le responsable logistique **décide** (humain dans la boucle).

---

## 2. Architecture du système

```mermaid
flowchart LR
    subgraph Data["Données réelles (zéro SMOTE)"]
        RAW["9 CSV Kaggle Olist\n96 203 commandes livrées"] --> FE["data.py + features.py\n32 variables causales"]
        FE --> TR["train.py (split temporel 65/15/20)\nHybride LogReg + LGBMRegressor"]
        TR --> MOD["models/ (.joblib, priors, stats)"]
        TR --> MLF["MLflow (mlflow.db)"]
    end

    subgraph RAG["Base documentaire sécurisée"]
        CORP["corpus/ (8 procédures .md\ndont 1 réservée admin)"] --> IDX["rag/index.py\nfiltre anti-injection + embeddings"]
        IDX --> STORE["index/ (vecteurs locaux)"]
    end

    subgraph Serve["Service API & Interface"]
        API["FastAPI (olist_delay/api/main.py)\n/v1/predict · /v1/explain · /v1/alerts\n/v1/question · /v1/claim · /v1/reindex"]
        SEC["security.py\nX-API-Key temps constant\nRBAC operateur / admin"]
        UI["Streamlit (ui/app.py)\nThème clair · .env côté serveur"]
        OLL["Ollama local\nqwen2.5:1.5b + qwen3-embedding:0.6b"]
        MON["monitoring.py + drift.py\nlogs sans PII + détection dérive"]
    end

    MOD --> API
    STORE --> API
    SEC --> API
    API <--> OLL
    API --> MON
    UI <-->|"HTTP + X-API-Key"| API
```

### Liste des décisions d'architecture (ADR)

| ADR | Titre | Décision clé |
|---|---|---|
| [ADR 001](docs/adr/001-traitement-desequilibre-sans-smote.md) | Traitement du déséquilibre sans SMOTE | 100 % données réelles (96 203 commandes), zéro donnée synthétique, gestion par `class_weight="balanced"` et réglage du seuil. |
| [ADR 002](docs/adr/002-modele-hybride-et-split-temporel.md) | Modèle hybride et split temporel | Découpage strictement chronologique ; `LogisticRegression` (généralise mieux post-grève) pour la classification + `LGBMRegressor` stationnaire pour la régression. |
| [ADR 003](docs/adr/003-assistant-rag-et-securite.md) | Assistant RAG et sécurité | RAG 100 % local (Ollama), filtre anti-injection à l'indexation, cloisonnement documentaire `operateur` vs `admin`, citations vérifiées. |
| [ADR 004](docs/adr/004-seuil-par-le-cout.md) | Choix du seuil par le coût métier | Seuil fixé à **`0,60`** par minimisation du coût réel (150 R$/retard raté, 20 R$/fausse alerte), devant 0,50 et le meilleur F1 (0,55). |

Documents associés : [Étude de conception](etude_de_conception.md), [Fiche du modèle](docs/model_card.md), [Audit de sécurité](docs/audit_securite_M7.md).

---

## 3. Résultats face aux critères d'acceptation et aux baselines

Évaluation sur le **jeu de test temporel strict** (19 241 commandes réelles du 27 mai au 29 août 2018 ; 1 020 retards réels, soit 5,3 %).

### 3.1 Classification des retards (`is_late`) et coût métier

| Modèle / Seuil | PR-AUC | ROC-AUC | Rappel | Précision | F1 | Coût métier (R$) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline « jamais d'alerte » | 0,053 | 0,500 | 0,0 % | 0,0 % | 0,000 | 153 000 R$ |
| `olist-delay` au seuil naïf `0,50` | 0,124 | 0,757 | 76,0 % | 10,8 % | 0,190 | 164 370 R$ |
| `olist-delay` au meilleur F1 (`0,55`) | 0,124 | 0,757 | 65,0 % | 12,2 % | 0,205 | 149 130 R$ |
| **`olist-delay 1.0.0` (seuil coût min `0,60`)** | **0,124** | **0,757** | **47,8 %** | **12,5 %** | 0,198 | **148 020 R$** |
| **Critère d'acceptation** | **$\ge 0{,}12$** | — | **$\ge 40\ \%$** | **$\ge 10\ \%$** | — | **Coût minimal** |

**Tous les critères de classification sont atteints** tout en évitant 1 368 fausses alertes par rapport au seuil F1 (`0,55`) et en économisant 16 350 R$ par rapport au seuil `0,50`.

### 3.2 Régression du délai réel (`delivery_days`)

| Modèle | MAE test (jours) | Gain vs Olist | Critère d'acceptation |
|---|---:|---:|---:|
| Baseline date promise Olist | 13,106 j | — | — |
| Baseline médiane constante | 4,955 j | −8,15 j | — |
| **`olist-delay 1.0.0` (`LGBMRegressor` L1)** | **3,976 j** | **−9,13 j** | **$\le 4{,}0\text{ j}$ (validé)** |

### 3.3 Explication exacte (`POST /v1/explain`) et Assistant RAG

- **Explicabilité :** la route `POST /v1/explain` vérifie exactement `base + somme(contributions) = logit` (identité testée en CI à `1e-4` près, donnant la même probabilité que `/v1/predict`).
- **RAG sécurisé (`python -m olist_delay.rag.evaluate`) :**
  - `hit@3 = 0,90` (9/10 questions métier pertinentes retrouvées dans le top 3),
  - Filtrage automatique d'une tentative d'injection dans `note_transporteur_pic_saisonnier.md`,
  - Cloisonnement vérifié : le document `contrat_tarifs_transporteurs_2026.md` (`<!-- acces: admin -->`) est strictement inaccessible au profil `operateur` et réservé au profil `admin`.

### 3.4 Couverture de tests automatisés (CI verte)

| Niveau | Fichiers de tests | Objectif |
|---|---|---|
| Données et surveillance | `test_data_features.py`, `test_monitoring_drift.py` | Zéro leakage, Haversine, causalité, logs sans PII, drift |
| Modèle et comportement | `test_train_predict.py`, `test_evaluation.py`, `test_explain.py`, `test_comportement.py` | Entraînement sans SMOTE, seuil coût, `base + contributions = logit`, direction, invariance, cas extrême |
| API et sécurité | `test_api.py` | Auth `X-API-Key`, RBAC, schémas Pydantic stricts, codes 401/403/503 |
| RAG et LLM | `test_llm_rag_security.py` | Anti-injection, isolation par rôle, refus hors corpus, extraction structurée |
| Livraison et conformité | `test_docker_ci.py`, `test_model_card.py` | Dockerfile non-root, Compose, CI, fiche modèle alignée sur `1.0.0` et seuil `0,60` |

---

## 4. Coûts (calcul et appels LLM)

| Poste | Technologie | Coût financier direct | Temps / ressources mesurés (CPU local) |
|---|---|---|---|
| Préparation + entraînement ML (`train.py`) | Python / scikit-learn / LightGBM | **0 €** (local / open-source) | ~18 s sur 96 203 commandes, < 1 Go RAM |
| Inférence API (`/v1/predict`, `/v1/explain`) | FastAPI + joblib | **0 €** | < 15 ms par commande |
| Indexation RAG (`rag/index.py`) | Ollama `qwen3-embedding:0.6b` local | **0 €** (zéro API payante) | ~41 s pour 8 documents (10 morceaux) |
| Requêtes RAG / Signalement (`/v1/question`, `/v1/claim`) | Ollama `qwen2.5:1.5b` local | **0 €** (pas de facturation par token) | ~3 à 6 s par appel sur CPU |
| Hébergement conteneurisé (`compose.yaml`) | Docker (API + UI + Ollama) | Coût serveur interne uniquement | ~2,5 Go RAM total avec modèle 1,5 B |

Le choix d'un LLM local léger (`1,5 B`) supprime tout coût variable par requête et garantit qu'aucune donnée logistique ne quitte l'infrastructure interne.

---

## 5. Limites et risques

| Risque / Limite | Impact | Mesure d'atténuation en place |
|---|---|---|
| **Chocs exogènes post-achat** (grèves transporteurs, météo) | Baisse brutale de rappel hors distribution | Détection automatique de dérive (`drift.py`), suivi mensuel dans le tableau de bord, procédure de cellule de crise dès 12 % de retards. |
| **Disparité régionale** (Nordeste / Norte : alertes 47–56 %, MAE 7–8 j) | Sur-alerte dans les États éloignés | Audit d'équité systématique par région dans `metrics.json`, tableau de bord et fiche modèle ; piste v1.1 : seuils calibrés par région. |
| **Hallucination ou injection dans le RAG** | Réponse erronée ou fuite de données tarifaires | Filtrage anti-injection à l'indexation, contrôle d'accès par rôle avant le prompt, vérification stricte des sources citées, refus explicite hors corpus. |
| **Exposition de la clé API** | Accès non autorisé à l'API | Clés stockées uniquement dans `.env` (ignoré par Git, jamais dans le rapport ni dans le code), chargées côté serveur par Streamlit, vérification en temps constant. |
| **Sur-confiance humaine** | Décision automatique injustifiée | Règle explicite humain-dans-la-boucle : toute relance ou modification de date promise est validée par un opérateur. |

---

## 6. Installation propre et démonstration

1. Cloner le dépôt au tag `v1.0` et se placer dans `projet/`.
2. Copier `.env.example` en `.env` et renseigner `OLIST_API_KEY` et `OLIST_ADMIN_KEY` *(clés de démonstration fournies à part, jamais stockées dans Git ni dans ce rapport)*.
3. Placer les 9 CSV Olist dans `data/raw/` puis lancer `python -m olist_delay.train` et `python -m olist_delay.rag.index`.
4. Démarrer l'application via `docker compose up --build` (ou en local : `uvicorn` sur le port `8000` et `streamlit` sur le port `8501`).
5. Ouvrir `http://127.0.0.1:8501` :
   - **Tableau de bord** : indicateurs globaux, carte des retards, tendance mensuelle et équité régionale.
   - **Évaluer une commande** : tester le scénario *Pic d'activité (SP → CE)* et inspecter le risque, le délai estimé et les facteurs déterminants.
   - **Alertes du jour** : importer un lot de 15 commandes et consulter le contrôle de stabilité.
   - **Assistant procédures** : poser une question opérationnelle (avec source vérifiée) et qualifier un incident ; vérifier le refus sur les tarifs en profil Opérateur puis l'accès en profil Administrateur.
