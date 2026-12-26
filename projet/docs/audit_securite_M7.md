# Audit de sécurité · Projet Olist Delay (Jalon M7)

**Équipe :** YEKHLEF Aya – SOUILI Wiam – ELAOUAZI Hafsa  ·  **Date :** 20/12/2026

| Domaine | Minimum demandé | État | Preuve (fichier / test / commande) |
|---|---|---|---|
| **Authentification** | Clé API obligatoire par rôle client | **OK** | `olist_delay/api/security.py` (`require_api_key` avec `secrets.compare_digest`, 401 si absente ou invalide) ; `tests/test_api.py::test_predict_requires_valid_key` |
| **Autorisation** | Rôles distincts là où le sujet en a besoin | **OK** | Deux rôles : `operateur` (`OLIST_API_KEY`) et `admin` (`OLIST_ADMIN_KEY`), `require_admin` (`403` sur `/v1/reindex`), filtrage `acces == "tous"` avant recherche dans `olist_delay/rag/index.py::chercher` ; `tests/test_api.py::test_rag_role_isolation_and_reindex_admin_only` |
| **Secrets** | Dans `.env` ; jamais dans le code, l'image Docker ou Git | **OK** | `.gitignore` et `.dockerignore` excluent `.env`, `data/`, `models/`, `index/`, `logs/` ; seul `.env.example` est versionné ; `tests/test_docker_ci.py::test_dockerfile_and_dockerignore_protect_secrets_and_data` |
| **Validation des entrées** | Bornes Pydantic strictes + longueur max vers LLM | **OK** | `olist_delay/api/schemas.py` (`extra="forbid"` rejette toute colonne de fuite comme `review_score`, `BrazilState` limité aux 27 codes officiels, `QuestionIn` 3–500 car., `ClaimIn` 3–1000 car.) ; `tests/test_api.py::test_predict_rejects_invalid_state_or_extra_leakage_field` |
| **Protection des données (PII)** | Pseudonymisation ; journaux sans données personnelles | **OK** | Avis clients exclus ; `olist_delay/monitoring.py::log_prediction` n'enregistre ni `customer_id`, ni `order_id`, ni code postal, ni clé API ; `tests/test_monitoring_drift.py::test_stats_and_prediction_log_exclude_pii` |
| **Dépendances & modèles** | Versions figées ; exécution locale souveraine | **OK** | `requirements.txt` et `requirements-docker.txt` entièrement figés (`==`) ; modèles Ollama locaux (`qwen2.5:1.5b`, `qwen3-embedding:0.6b`) ; `tests/test_docker_ci.py::test_requirements_docker_are_pinned_and_lean` |
| **Anti-injection & CORS** | Défense en profondeur RAG + CORS explicite | **OK** | Filtre `retirer_injections` à l'indexation + balises `<document>` + vérification sources ; CORS restreint (`OLIST_CORS_ORIGINS`, joker `*` interdit) ; `tests/test_api.py::test_cors_allows_streamlit_and_blocks_unknown_origin`, `tests/test_llm_rag_security.py` |
| **Points de vigilance production** | Rate limiting public + port Ollama `11434` | **À prévoir hors prototype** | Ajouter un rate limiter sur `/health` et `/stats` via reverse proxy en production ; garder Ollama lié à `127.0.0.1:11434` (pas d'authentification native sur Ollama). |
