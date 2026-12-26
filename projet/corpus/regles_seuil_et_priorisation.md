# Règles de seuil, revue quotidienne et réentraînement mensuel

## Revue quotidienne de 9 h
L'équipe logistique traite chaque matin à 9 h la liste des commandes signalées depuis la veille, triées par probabilité décroissante de retard. Pour rester compatible avec la capacité humaine (~215 commandes par jour sur la marketplace), le volume d'alertes quotidiennes doit rester inférieur à 30 alertes par jour.

## Réglage du seuil et suivi de dérive
- Le seuil de décision est réglé sur une fenêtre de validation temporelle pour viser un rappel d'au moins 40 % à une précision minimale de 10 %, sans utiliser de données synthétiques (SMOTE est interdit).
- Chaque mois, l'équipe compare le taux de retard prévu au taux réellement observé et lance la détection de dérive (`python -m olist_delay.drift`).
- Si un écart supérieur à 1,0 écart-type est détecté sur une variable clé (distance, délai promis ou tension récente) ou si le taux de retard réel s'écarte de plus de 5 points du taux de référence, un réentraînement complet sur données réelles est déclenché.
