# Olist Delay — Prédiction des retards de livraison & Assistant RAG logistique

**Équipe projet :** YEKHLEF Aya · SOUILI Wiam · ELAOUAZI Hafsa

Application intelligente complète construite sur les **données réelles Kaggle Olist** (`olistbr/brazilian-ecommerce`, 96 203 commandes livrées, **zéro SMOTE / zéro donnée synthétique**), intégrant l'ensemble de la chaîne MLOps vue en cours (TP1 → TP9) :
- **ML double tâche** : classification du risque de retard (`is_late`) + régression du délai de livraison en jours (`delivery_days`) + **explications locales (SHAP / contributions)**.
- **Suivi MLflow** (`mlflow.db`) et **audit d'équité par région brésilienne**.
- **API FastAPI sécurisée** (clés par rôle `operateur` / `admin`, CORS explicite, validation Pydantic stricte `extra="forbid"`).
- **Interface Streamlit** (4 onglets : *Données & Équité*, *Prédiction & SHAP*, *Revue de 9 h*, *Assistant RAG*).
- **Assistant RAG logistique sécurisé** (Ollama local `qwen2.5:1.5b` + `qwen3-embedding:0.6b`, citations vérifiées, document `<!-- acces: admin -->` isolé avant la recherche, filtre anti-injection indirecte).
- **Surveillance & dérive** (`/health`, `/stats`, `logs/predictions.jsonl` sans PII, `olist_delay.drift`) + **Docker Compose** + **CI GitHub Actions** (`.github/workflows/ci-projet.yml`).

## Installation et données réelles

```powershell
cd projet
pip install -r requirements.txt
pip install -e . --no-deps
copy .env.example .env    # choisissez OLIST_API_KEY et OLIST_ADMIN_KEY
```

Placez les 6 fichiers CSV réels d'Olist (`olistbr/brazilian-ecommerce`) dans `projet/data/raw/`, puis :

```powershell
python -m olist_delay.data                     # nettoie et génère data/processed/orders_features.parquet
python -m olist_delay.train                    # entraîne le modèle hybride (zéro SMOTE) + log MLflow
python -m olist_delay.rag.index                # indexe corpus/ (retire la phrase piégée)
python -m pytest                               # suite complète (sans réseau ni Ollama)
ruff check olist_delay tests ui                # vérification qualité code
```

## Lancer l'API, Streamlit, la CLI et la surveillance

```powershell
# Terminal 1 : API FastAPI (http://localhost:8000/docs)
uvicorn olist_delay.api.main:app --reload --env-file .env

# Terminal 2 : Tableau de bord Streamlit (http://localhost:8501)
python -m streamlit run ui/app.py

# CLI package (TP4)
olist-predict --price 149.9 --freight 28.5 --estimated-days 14 --seller-state SP --customer-state BA

# Simulation de commandes réelles et détection de dérive (TP7)
python -m olist_delay.simulate --key <OLIST_API_KEY> --n 40
python -m olist_delay.simulate --key <OLIST_API_KEY> --n 40 --stress-peak
python -m olist_delay.drift

# Assistant RAG en CLI (TP8-TP9)
python -m olist_delay.rag.answer "À quelle heure démarre la revue quotidienne ?"
python -m olist_delay.rag.answer --role admin "Quel est le tarif du Transporteur Express Sudeste ?"
```

## Docker Compose

```powershell
docker compose up -d --build
docker compose logs -f api
docker compose down
```

## Documentation et décisions d'architecture
- Étude de conception (v2, 3 membres, abandon SMOTE) : `etude_de_conception.md`
- ADR 001 (abandon SMOTE / 100 % données réelles) : `docs/adr/001-traitement-desequilibre-sans-smote.md`
- ADR 002 (architecture hybride et split temporel) : `docs/adr/002-modele-hybride-et-split-temporel.md`
- ADR 003 (assistant RAG et sécurité) : `docs/adr/003-assistant-rag-et-securite.md`
- Audit de sécurité (jalon M7) : `docs/audit_securite_M7.md`
