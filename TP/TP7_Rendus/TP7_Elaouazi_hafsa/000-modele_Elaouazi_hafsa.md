# ADR 000 : Stratégie de déploiement, livraison du modèle et retour arrière (Rollback)

Date : 30/11/2026 · Auteure : ELAOUAZI Hafsa

## Contexte
Le système MaintAI de prédiction de panne doit être déployé en production sur une machine cliente de manière fiable, reproductible et sécurisée. Deux contraintes fondamentales s'imposent :
1. La machine hôte de déploiement ne doit disposer d'aucun environnement Python local ni du code source.
2. Le système doit pouvoir revenir à la version antérieure (rollback) en moins d'une minute en cas de régression ou d'anomalie détectée en production.

## Options étudiées

1. **Option A : Déploiement par livraison du code source (`git pull` + exécution locale)**
   - *Avantages* : Aucune infrastructure de conteneurisation préalable requise.
   - *Inconvénients* : Dépendance forte aux packages système et versions de Python de la machine hôte ; absence de garantie que les tests CI ont validé le code ; retour arrière lent et risqué nécessitant des manipulations Git manuelles.

2. **Option B (Retenue) : Image Docker immuable publiée sur GHCR, modèle en artefact et orchestration Docker Compose**
   - *Avantages* :
     - Image Docker testée et construite automatiquement par la CI GitHub Actions, étiquetée avec un tag de version immuable (ex. `v0.5.0`, `v0.5.1`).
     - Séparation stricte : le runtime Python est encapsulé dans le conteneur ; le modèle et les données sont injectés via des volumes en lecture seule (`./models:/app/models:ro`, `./data:/app/data:ro`).
     - Retour arrière quasi instantané (< 10 secondes) par simple modification de la variable `MAINTAI_IMAGE` dans le fichier `.env` suivi de `docker compose up -d`.
   - *Inconvénients* :
     - Nécessite l'accès au registre de conteneurs (`ghcr.io`) et la configuration des visibilités de packages.
     - Nécessite de synchroniser le dossier des modèles issu de l'artefact CI à côté du fichier compose.

## Décision
Nous retenons l'**Option B**.
L'application est conteneurisée et publiée sur le registre GitHub Packages (`ghcr.io/wiamsouili/maintai:<tag>`). Le déploiement est orchestré par `deploy/compose.yaml` avec injection des variables via un fichier `.env`. Le modèle entraîné par la CI est livré sous forme d'artefact zippé (`maintai-modele`) et monté en volume.

## Conséquences
- Déploiement portable, standardisé et sans prérequis Python sur la machine cible.
- Rollback ultra-rapide et fiable en production par modification du tag dans le fichier `.env`.
- Surveillance opérationnelle standardisée via les logs du conteneur (`docker compose logs api`) et détection de dérive dans le conteneur (`docker compose exec api python -m maintai.drift`).
