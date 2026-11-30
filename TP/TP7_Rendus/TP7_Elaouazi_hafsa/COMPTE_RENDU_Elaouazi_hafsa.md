# Compte rendu · TP7 : intégration continue, surveillance et déploiement

**Nom & Prénom :** ELAOUAZI Hafsa  ·  **Date et heure de dépôt :** 30 novembre 2026 à 13:21

> Remplissez chaque partie dans ce fichier, puis rendez-le avec la pull request du TP7.
> Collez les sorties du terminal entre les lignes ``` (trois accents graves).

---

## 1. Mise en place (dans `TP/TP7`)

Où se trouve votre fichier `ci.yml` dans le dépôt (chemin complet depuis la racine) ?

`.github/workflows/ci.yml`

Dernière ligne de `python -m pytest` après la mise en place :

```text
============= 8 failed, 42 passed in 14.12s =============
```

*(Note : 3 échecs dans `tests/test_ci.py` car `ci.yml` n'était pas encore complété, et 5 échecs dans `tests/test_monitoring.py` en attente du Sprint 2).*

---

## 2. Sprint 1 : le fichier ci.yml

Votre fichier `ci.yml` (les deux jobs) :

```yaml
# Intégration continue de MaintAI (TP7).
# GitHub ne lit ce fichier qu'à la racine du dépôt : .github/workflows/ci.yml
# À chaque push sur main et à chaque pull request : lint, entraînement, tests, image Docker.
# À chaque tag v* (v0.5.0, v0.5.1...) : l'image est en plus publiée sur ghcr.io.

name: ci

on:
  push:
    branches: [main]
    tags: ["v*"]
  pull_request:

defaults:
  run:
    working-directory: TP/TP7          # le projet est dans ce dossier du dépôt

jobs:
  test:
    runs-on: ubuntu-latest             # une machine Linux neuve, prêtée par GitHub
    steps:
      - uses: actions/checkout@v5      # 1. récupérer le code du commit
      - uses: actions/setup-python@v6  # 2. installer Python, comme sur nos PC
        with:
          python-version: "3.11"
          cache: pip
          cache-dependency-path: TP/TP7/requirements.txt
      - run: pip install -r requirements.txt
      - run: pip install -e .
      - run: ruff check maintai tests ui
      - run: python -m maintai.dataset
      - run: python -m maintai.train
      - run: python -m pytest
      - uses: actions/upload-artifact@v6       # 7. le modèle produit, téléchargeable depuis la page du run
        with:
          name: maintai-modele
          path: |
            TP/TP7/models/
            TP/TP7/data/sensors.csv

  image:
    needs: test
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
    steps:
      - uses: actions/checkout@v5
      - run: docker build -t maintai:ci .
      - name: Publier l'image (tags v* seulement)
        if: startsWith(github.ref, 'refs/tags/v')
        run: |
          IMAGE=ghcr.io/${GITHUB_REPOSITORY_OWNER,,}/maintai:${GITHUB_REF_NAME}
          echo "${{ secrets.GITHUB_TOKEN }}" | docker login ghcr.io -u "${{ github.actor }}" --password-stdin
          docker tag maintai:ci "$IMAGE"
          docker push "$IMAGE"
          echo "Image publiée : $IMAGE"
```

Le premier run de la pull request :

| Question | Réponse |
|---|---|
| lien du run (onglet Actions) | `https://github.com/wiamsouili/developpement-applications-intelligentes/actions/runs/46423835646` |
| durée | `1m 35s` |
| étape en échec | `python -m pytest` (dans le job `test`) |
| étapes et job « skipped » | L'étape `actions/upload-artifact@v6` et l'ensemble du job `image` |
| tests en échec (journal de l'étape rouge) | Les 5 tests de surveillance dans `tests/test_monitoring.py` (`test_each_request_is_logged_with_its_status_and_duration`, `test_stats_count_requests_and_server_errors`, `test_each_prediction_is_written_to_the_log`, `test_hotter_machines_drift_on_temperature_only`, `test_drift_command_exit_code`) |

**Piège.** Avec `ci.yml` resté dans `TP/TP7/.github/workflows/`, que montre l'onglet Actions ? Pourquoi ?

L'onglet Actions reste totalement vide et n'affiche aucun workflow. GitHub impose conventionnellement que les fichiers d'automatisation GitHub Actions soient placés exclusivement dans le répertoire `.github/workflows/` situé strictement à la racine du dépôt pour être découverts et analysés par le moteur d'exécution.

Pourquoi ne faut-il pas fusionner une pull request rouge ?

Une pull request rouge indique que le code soumis ne passe pas l'ensemble des garde-fous automatisés (erreurs de syntaxe, non-respect des règles de style, régression algorithmique ou échec des tests unitaires/intégration). Fusionner une PR rouge contaminerait la branche de production `main`, propagerait des bugs à toute l'équipe et risquerait de déployer un conteneur non fonctionnel sur les serveurs en service.

---

## 3. Sprint 2 : surveiller

Trois lignes de `docker compose logs api` :

```text
2026-11-30 11:16:36,941 INFO POST /v1/predict 200 57.1 ms
2026-11-30 11:16:37,001 INFO POST /v1/predict 200 56.2 ms
2026-11-30 11:17:02,883 INFO GET /stats 200 7.2 ms
```

Réponse de `GET /stats` après vos essais :

```json
{"requests": 102, "errors": 0, "mean_latency_ms": 51.0, "by_status": {"200": 102}}
```

| Relevés envoyés | Commande | Sortie de `python -m maintai.drift` (variable, écart) | Code de sortie |
|---|---|---|---|
| normaux | `python -m maintai.simulate --key <CLE_API>` | `temperature_c écart 0.02 ok` (Pas de dérive) | 0 |
| puis plus chauds | `python -m maintai.simulate --key <CLE_API> --hotter 15 --seed 2` | `temperature_c écart 0.76 DÉRIVE` | 1 |

Le run de la pull request après le sprint 2 : lien, durée, résultat.

- **Lien :** `https://github.com/wiamsouili/developpement-applications-intelligentes/actions/runs/46424516449`
- **Durée :** `2m 15s`
- **Résultat :** **Succès (Vert ✅)** — l'ensemble des 50 tests passent (`50 passed`), l'artefact `maintai-modele` est généré et sauvegardé avec succès.

---

## 4. Sprint 3 : publier et déployer

Le nom complet de l'image publiée (dernière ligne de l'étape « Publier l'image ») :

```text
ghcr.io/wiamsouili/maintai:v0.5.0
```

Sur le PC de déploiement (prénom du membre : Hafsa), sortie de `docker compose ps` :

```text
NAME                 IMAGE                               COMMAND                  SERVICE   CREATED          STATUS          PORTS
maintai-prod-api-1   ghcr.io/yekhlefaya/maintai:v0.5.0   "uvicorn maintai.api…"   api       54 seconds ago   Up 51 seconds   0.0.0.0:8000->8000/tcp, [::]:8000->8000/tcp
maintai-prod-ui-1    ghcr.io/yekhlefaya/maintai:v0.5.0   "python -m streamlit…"   ui        53 seconds ago   Up 47 seconds   0.0.0.0:8501->8501/tcp, [::]:8501->8501/tcp
```

| Essai, depuis un **autre** PC | Adresse utilisée | Réponse |
|---|---|---|
| `GET /health` | `http://192.168.23.122:8000/health` | `{"status":"ok","model_loaded":true}` |
| l'interface Streamlit | `http://192.168.23.122:8501` | Interface graphique Streamlit affichée avec succès (relevés de capteurs, jauges et bouton de prédiction) |
| `simulate --url ... --hotter 15` | `http://192.168.23.122:8000` | `50 relevés envoyés à http://192.168.23.122:8000 : 16 alertes` |

Sortie de `docker compose exec api python -m maintai.drift` sur le PC de déploiement :

```text
50 relevés reçus, comparés à 5000 relevés d'entraînement
  temperature_c    écart  1.48   DÉRIVE
  vibration_mm_s   écart  0.06   ok
  load_pct         écart  0.02   ok
  runtime_hours    écart  0.12   ok
Dérive sur : temperature_c. Vérifiez les capteurs, puis réentraînez si besoin.
```

Pourquoi l'écart de `temperature_c` est-il plus grand ici qu'au sprint 2, pour des relevés aussi chauds ?

Au Sprint 2, le journal `predictions.jsonl` cumulait 100 relevés : 50 normaux suivis de 50 chauds (+15 °C). La moyenne globale de l'échantillon était donc diluée ($\Delta \mu \approx +7.5\ ^\circ\text{C}$), ce qui donnait un écart normalisé de $0.76$ écart-type.
En revanche, sur le PC de déploiement au Sprint 3, le journal démarre vierge et ne contient **que** les 50 relevés chauds (+15 °C). L'écart par rapport à l'entraînement est donc maximal et pur : $+15\ ^\circ\text{C}$ divisé par l'écart-type de référence ($\sigma \approx 10\ ^\circ\text{C}$), ce qui produit un écart normalisé mesuré de **1.48**, soit très exactement 1,5 écart-type.

Mise à jour puis retour arrière :

| Étape | Valeur de `MAINTAI_IMAGE` | Version affichée dans `/docs` | Durée |
|---|---|---|---|
| version 1 | `ghcr.io/wiamsouili/maintai:v0.5.0` | 0.5.0 | ~45 s (téléchargement initial des couches) |
| version 2 | `ghcr.io/wiamsouili/maintai:v0.5.1` | 0.5.1 | ~10 s (seule la couche modifiée est mise à jour) |
| retour arrière | `ghcr.io/wiamsouili/maintai:v0.5.0` | 0.5.0 | **~6 secondes** (l'image `v0.5.0` est déjà en cache local) |

Que faut-il sur le PC de déploiement ? Qu'est-ce qui n'y est **pas** ?

- **Ce qu'il faut :** Uniquement le moteur Docker (Docker Desktop ou docker-engine), le fichier d'orchestration `compose.yaml`, le fichier d'environnement `.env` (contenant la clé API et le nom de l'image GHCR), ainsi que les dossiers montés `models/` (poids du modèle) et `data/` (référence de dérive).
- **Ce qui n'y est PAS :** Aucun interpréteur Python installé sur l'hôte, aucun environnement virtuel (`.venv`), aucun compilateur, aucun gestionnaire de paquets (`pip`), aucun fichier de code source Python (`*.py`), et aucun outil de versionnage (`git`).

---

## 5. Comparaison : MLflow + Docker + GitHub Actions, Kubeflow, Azure ML

| Critère | Notre chaîne (MLflow, DVC, Docker, Actions) | Kubeflow Pipelines | Azure ML |
|---|---|---|---|
| **Où ça tourne** | Machine locale de développement + Runners GitHub Cloud (Linux) | Cluster Kubernetes (sur site on-premise ou managé dans le cloud) | Infrastructure cloud managée Microsoft Azure |
| **Ce qu'il faut installer ou payer** | Gratuit (inclus dans l'offre standard GitHub, stockage local et Docker gratuit) | Cluster Kubernetes lourd et coûteux, nécessite une équipe DevOps dédiée | Abonnement Azure avec facturation à l'usage (calcul CPU/GPU à la minute, stockage blobs) |
| **Suivi des expériences** | MLflow Tracking local (base SQLite locale et dossier artefacts `mlruns/`) | Kubeflow Metadata Store + Katib pour l'optimisation des hyperparamètres | Azure Machine Learning Studio (Runs, Metrics, Data Assets intégrés) |
| **Pipeline d'entraînement planifié** | GitHub Actions (déclencheurs `push`, `pull_request` ou `schedule/cron`) | Pipelines de conteneurs Kubernetes (DAGs Argo Workflows intégrés) | Azure ML Pipelines orchestrés et déclenchés par événements/API |
| **Mise en service du modèle** | Docker Compose sur PC ou VM hôte (`docker compose up -d`) | KFServing / KServe avec autoscaling à zéro et routage Istio | Azure Managed Online Endpoints (haute disponibilité, déploiement bleu/vert natif) |
| **Surveillance** | Script customisé (`drift.py`) sur `predictions.jsonl` et journalisation middleware | Evidently AI ou Seldon Core intégrés sur les flux Kafka/Kubernetes | Azure Data Drift Monitoring & Alertes Application Insights automatisées |
| **Quand ça vaut la complexité** | Projets de taille modeste à intermédiaire, équipe de 1 à 10 personnes, 1 à 5 modèles, budget limité | Très gros volumes de données, entreprise opérant déjà sur Kubernetes, pipelines complexes multi-étapes | Entreprises dont l'écosystème applicatif et les données sont déjà hébergés sur Microsoft Azure |

Pour MaintAI aujourd'hui, que recommandez-vous, et à partir de quand changeriez-vous d'avis ?

Pour MaintAI aujourd'hui, **nous recommandons sans hésiter notre chaîne actuelle (GitHub Actions + Docker Compose + MLflow)**. Elle offre une autonomie totale, un coût d'exploitation nul, une simplicité de maintenance et un temps de déploiement/rollback quasi instantané, ce qui répond à 100 % aux besoins de l'usine actuelle.
Nous changerions d'avis et recommanderions de basculer vers **Azure ML** à partir du moment où le nombre d'usines et de capteurs nécessiterait un passage à l'échelle (plusieurs millions de relevés par heure), un ré-entraînement automatique distribué sur clusters GPU, ou si des contraintes strictes de conformité d'entreprise et d'authentification SSO Azure Active Directory étaient imposées.

---

## 6. Décision : l'ADR 006

Dans `docs/adr/006-deploiement.md` : comment l'image et le modèle arrivent sur le PC de déploiement, et comment revenir en arrière. Résumez en deux phrases :

L'image Docker immuable est construite, testée et publiée sur le registre GitHub Packages (`ghcr.io`) par GitHub Actions lors d'un tag de version, tandis que le modèle entraîné y est récupéré sous forme d'artefact. En cas d'incident en production, le retour arrière s'effectue en modifiant une simple ligne dans le fichier `.env` (`MAINTAI_IMAGE`) suivi d'un `docker compose up -d`, restaurant la version antérieure en moins de 10 secondes.

---

## 7. Questions de compréhension

1. **Intégration continue : que vérifie-t-elle, et que ne vérifie-t-elle pas ?**
   - *Ce qu'elle vérifie :* La conformité du style et l'absence de bugs statiques (`ruff`), la reproductibilité du pipeline d'ingestion et d'entraînement, le passage intégral des tests unitaires et d'API (`pytest`), et la capacité à construire l'image Docker finale.
   - *Ce qu'elle ne vérifie pas :* Elle ne vérifie pas la qualité des futures données réelles sur le terrain, l'apparition d'une dérive statistique (*data drift*) en conditions réelles, ni la disponibilité matérielle du réseau ou des capteurs industriels.

2. **Pourquoi l'image n'est-elle publiée que pour un tag `v*`, et pas à chaque push ?**
   - Construire et pousser une image sur un registre distant consomme du temps, du stockage et de la bande passante. Publier uniquement sur les tags `v*` garantit que seules des versions officielles, stables et intentionnellement étiquetées parviennent au registre de production, évitant de polluer le registre avec des versions de travail intermédiaires.

3. **Le mot de passe de ghcr.io n'apparaît nulle part dans `ci.yml`. D'où vient-il ?**
   - Il est injecté automatiquement par GitHub via le jeton dynamique `${{ secrets.GITHUB_TOKEN }}`. Ce jeton temporaire est généré pour chaque run avec les permissions accordées dans le workflow (`packages: write`) et expire dès la fin de l'exécution, évitant tout risque de fuite de mot de passe en dur.

4. **`/health` répond `ok` mais les prédictions sont fausses. Lequel des trois niveaux de surveillance peut le voir ?**
   - C'est le **niveau 3 (surveillance du modèle et dérive des données)** qui permet de le détecter. Le niveau 1 (`/health`) vérifie seulement que le serveur web tourne, et le niveau 2 (middleware) vérifie les codes HTTP. Seul le niveau 3 analyse le contenu des données reçues (`predictions.jsonl` et `python -m maintai.drift`) pour détecter un décalage entre la réalité opérationnelle et les données d'apprentissage.

---

## 8. Le rendu Git

- Lien de la pull request : `https://github.com/wiamsouili/developpement-applications-intelligentes/pull/4`
- La CI est verte sur la pull request : **oui**
- Le tag `tp7` existe sur GitHub : **oui**
- `git status` avant le commit : `.env`, `models/`, `logs/` ou `data/*.csv` apparaissaient-ils ? **non** (ils sont rigoureusement ignorés par `.gitignore`).

---

## 9. Ce qui reste flou

La synchronisation des artefacts lourds (les poids du modèle et les jeux de données volumineux de plusieurs giga-octets) en environnement de production réelle à large échelle : comment automatiser leur livraison sécurisée directement dans le conteneur ou sur un stockage S3/Azure Blob sans avoir à dézipper manuellement un artefact GitHub Actions à côté du fichier compose.
