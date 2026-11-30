# ADR 006 : Stratégie de déploiement et de retour arrière (Rollback)

Date : 30/11/2026 · Auteure : YEKHLEF Aya

## Contexte
Le système MaintAI de prédiction de panne doit être déployé en production de manière fiable, testée et reproductible. Le chef de projet impose trois contraintes fondamentales :
1. La version en service doit être une version validée par l'intégration continue.
2. La machine de déploiement ne doit pas dépendre d'outils de développement (ni code source, ni compilateur, ni environnement Python local).
3. En cas d'anomalie ou de régression sur une nouvelle version, un retour arrière (rollback) vers la version précédente doit pouvoir s'effectuer en moins d'une minute.

## Options étudiées

1. **Option A : Déploiement manuel par clonage de dépôt (`git pull` + `venv` local)**
   - *Avantages* : Aucune infrastructure de conteneurs requise.
   - *Inconvénients* : Forte adhérence à l'environnement de la machine hôte (version de Python, dépendances système, risques de conflits). Les tests ne sont pas garantis avant mise en ligne. Le retour arrière implique des manipulations Git manuelles lentes et risquées.

2. **Option B : Conteneurisation Docker immuable, registre GHCR et orchestration Compose (Retenue)**
   - *Avantages* :
     - **Immuabilité et traçabilité** : Chaque version est construite et testée par GitHub Actions, puis taguée de manière unique (ex. `v0.5.0`, `v0.5.1`) sur le registre GitHub Packages (`ghcr.io`).
     - **Isolation complète** : La machine cible ne nécessite aucun runtime Python, uniquement Docker.
     - **Rollback instantané** : Revenir à la version précédente se fait en modifiant la variable `MAINTAI_IMAGE` dans le fichier `.env` puis en exécutant `docker compose up -d` (moins de 10 secondes d'interruption).
     - **Couplage modèle/artefact** : Le modèle sérialisé produit lors du même run de CI est attaché en tant qu'artefact téléchargeable (`maintai-modele`).
   - *Inconvénients* :
     - Nécessite la configuration des droits d'accès au registre (visibilité publique du package sur GHCR).
     - Le volume des poids du modèle (`models/`) et des données de référence (`data/`) doit être monté à côté du fichier `compose.yaml`.

## Décision
Nous choisissons l'**Option B** : déploiement en production par conteneur Docker pré-construit et publié sur GitHub Packages (`ghcr.io`), orchestré par Docker Compose (`deploy/compose.yaml`) avec configuration externalisée dans un fichier `.env`.

Les poids du modèle et le jeu de référence pour la dérive sont fournis sous forme d'artefacts versionnés par la CI GitHub Actions.

## Conséquences
- Déploiement en une seule commande (`docker compose up -d`).
- Changement de version et retour arrière instantanés sans reconstruction ni compilation.
- Surveillance standardisée (logs de conteneur, métriques via `/stats` et détection de dérive via `docker compose exec api python -m maintai.drift`).
