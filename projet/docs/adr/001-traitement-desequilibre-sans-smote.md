# ADR 001 : Traitement du déséquilibre des classes sans données synthétiques (abandon de SMOTE)

Date : 20/12/2026 · Auteures : YEKHLEF Aya, SOUILI Wiam, ELAOUAZI Hafsa

## Contexte
Sur les 96 203 commandes livrées réelles du jeu de données Olist (2017–2018), les retards représentent une classe minoritaire (6,8 % globalement, 9,1 % sur le train, 7,9 % sur la validation et 5,3 % sur le test temporel). La première ébauche de l'étude de conception envisageait SMOTE, mais la contrainte pédagogique et métier interdit toute création de fausses données synthétiques et impose de conserver 100 % de données réelles.

## Options étudiées

1. **SMOTE (suréchantillonnage synthétique — écarté)** :
   - *Avantages* : rééquilibre artificiellement la classe minoritaire dans les plis d'entraînement.
   - *Inconvénients* : crée des commandes fictives par interpolation linéaire (incohérentes avec des variables géographiques, calendaires et catégorielles réelles), dégrade la calibration des probabilités et ne respecte pas l'exigence de travailler uniquement sur de vraies données.

2. **Changement de dataset vers DataCo (~54 % de retards — écarté)** :
   - *Avantages* : classes naturellement quasi équilibrées.
   - *Inconvénients* : taux de retard de 54 % peu réaliste pour une marketplace réelle, fuites connues dans certaines colonnes et perte de toute l'étude de conception déjà rédigée sur Olist.

3. **100 % données réelles Olist + pondération de la perte + réglage du seuil + feature engineering causal (retenue)** :
   - *Avantages* : aucune ligne inventée (6 534 vrais retards réels déjà disponibles) ; aligné sur la pratique industrielle (et sur MaintAI) ; permet d'exploiter toute la richesse des 6 tables Olist (distance Haversine, délai promis rapporté à la distance, historique vendeur et route strictement antérieur aux livraisons déjà connues, tension marketplace sur 14 jours, jours fériés officiels du Brésil).
   - *Inconvénients* : exige un réglage soigneux du seuil de décision sur une validation temporelle et un suivi mensuel de la dérive car le taux de base fluctue fortement (1 % à 19 % selon les mois).

## Décision
Nous **abandonnons définitivement SMOTE** et conservons **100 % des vraies commandes Olist**. Le déséquilibre est traité uniquement par :
1. La **pondération des classes dans la fonction de perte** (`class_weight="balanced"` / `scale_pos_weight`).
2. Le **réglage du seuil de décision** sur la validation chronologique (`select_threshold`), évalué via **PR-AUC**, **rappel** et **précision** (jamais l'accuracy seule).
3. Un **feature engineering métier strictement causal** (zéro fuite temporelle vérifiée par `test_causal_features_have_zero_future_leakage`).

## Conséquences
- **Ce que cela facilite :** crédibilité métier totale (zéro commande inventée), conformité aux exigences du cours, et doublage de la PR-AUC sur le test temporel (`0,063` → `0,1240`, critère `≥ 0,12` atteint) avec **rappel `47,8 %` ≥ 40 %** et **précision `12,5 %` ≥ 10 %**.
- **Ce que cela rend plus difficile :** lorsque le taux de retard global chute (ex. 19 % en mars 2018 → 1 % en juin 2018), un seuil fixe peut devenir trop conservateur ou trop sensible.
- **Ce qu'il faudra surveiller :** le taux d'alerte quotidien via `python -m olist_delay.drift` et une recalibration mensuelle du seuil si le taux de retard observé s'écarte de plus de 5 points du taux de référence.
