# Olist Logistique (`olist-delay` v1.0.0) — Prédiction des retards & Assistant procédures

**Équipe projet :** YEKHLEF Aya · SOUILI Wiam · ELAOUAZI Hafsa

Application intelligente complète construite sur les **données réelles Kaggle Olist** (`olistbr/brazilian-ecommerce`, 96 203 commandes livrées, **zéro SMOTE / zéro donnée synthétique**), couvrant l'ensemble de la chaîne MLOps (TP1 → TP10) :

- **ML double tâche** : classification du risque de retard (`is_late`) + régression du délai en jours (`delivery_days`), seuil optimal choisi par le coût métier (`0,60`, [ADR 004](docs/adr/004-seuil-par-le-cout.md)).
- **Explicabilité exacte** : module `olist_delay.explain` (`importance_globale`, `contributions` avec `base + somme(contributions) = logit`) et route dédiée `POST /v1/explain`.
- **Suivi MLflow & équité régionale** : runs tracés dans `mlflow.db`, audit par région brésilienne, fiche complète dans [docs/model_card.md](docs/model_card.md).
- **API FastAPI sécurisée** : clés par rôle (`operateur` / `admin`) en temps constant, CORS explicite, validation Pydantic stricte (`extra="forbid"`).
- **Interface client Streamlit en thème clair** : 5 sections (*Tableau de bord*, *Évaluer une commande*, *Alertes du jour*, *Assistant procédures*, *Paramètres*), authentification automatique depuis `.env`.
- **Assistant RAG sécurisé** : Ollama local (`qwen2.5:1.5b` + `qwen3-embedding:0.6b`), filtre anti-injection, isolation documentaire `<!-- acces: admin -->`, sources vérifiées (`hit@3 = 90 %`).
- **Surveillance, tests, Docker & CI** : `/health`, `/stats`, `logs/predictions.jsonl` sans PII, `olist_delay.drift`, tests de comportement et de conformité, `Dockerfile` non-root, `compose.yaml` et `.github/workflows/ci-projet.yml`.

## Installation sur une machine propre

```powershell
cd projet
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps --no-build-isolation
copy .env.example .env    # renseignez OLIST_API_KEY et OLIST_ADMIN_KEY
```

Placez les CSV réels d'Olist (`olistbr/brazilian-ecommerce`) dans `projet/data/raw/`, puis exécutez :

```powershell
python -m olist_delay.data           # génère data/processed/orders_features.parquet
python -m olist_delay.train          # entraîne le modèle hybride v1.0.0 (zéro SMOTE) + MLflow
python -m olist_delay.evaluation     # tableau des seuils par coût métier (seuil optimal 0,60)
python -m olist_delay.explain        # importance globale et explication locale exacte
python -m olist_delay.rag.index      # construit l'index local Ollama (filtre anti-injection)
python -m pytest                     # suite complète (données, modèle, comportement, API, RAG, fiche)
ruff check olist_delay tests ui      # vérification qualité code
```

## Lancer l'API, l'interface et la CLI

```powershell
# Terminal 1 : API FastAPI (http://127.0.0.1:8000/docs)
uvicorn olist_delay.api.main:app --env-file .env --host 127.0.0.1 --port 8000

# Terminal 2 : Interface client Streamlit (http://127.0.0.1:8501)
python -m streamlit run ui/app.py

# CLI package
olist-predict --price 149.9 --freight 28.5 --estimated-days 14 --seller-state SP --customer-state BA

# Simulation de trafic et détection de dérive
python -m olist_delay.simulate --key <OLIST_API_KEY> --n 40
python -m olist_delay.drift

# Assistant RAG en CLI
python -m olist_delay.rag.answer "À quelle heure démarre la revue quotidienne ?"
python -m olist_delay.rag.answer --role admin "Quel est le tarif du Transporteur Express Sudeste ?"
```

## Docker Compose

```powershell
docker compose up -d --build
docker compose logs -f api
docker compose down
```

## Documentation et livrables

- **Rapport final :** [RAPPORT.md](RAPPORT.md)
- **Fiche du modèle (`v1.0.0`) :** [docs/model_card.md](docs/model_card.md)
- **Étude de conception (v2) :** [etude_de_conception.md](etude_de_conception.md)
- **Décisions d'architecture (ADR) :**
  - [ADR 001 — Traitement du déséquilibre sans SMOTE](docs/adr/001-traitement-desequilibre-sans-smote.md)
  - [ADR 002 — Modèle hybride et split temporel](docs/adr/002-modele-hybride-et-split-temporel.md)
  - [ADR 003 — Assistant RAG et sécurité](docs/adr/003-assistant-rag-et-securite.md)
  - [ADR 004 — Choix du seuil par le coût métier](docs/adr/004-seuil-par-le-cout.md)
- **Audit de sécurité :** [docs/audit_securite_M7.md](docs/audit_securite_M7.md)
