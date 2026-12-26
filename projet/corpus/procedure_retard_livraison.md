# Procédure : traitement d'une commande à risque de retard

Cette procédure s'applique à toutes les commandes signalées par le modèle Olist Delay lors de la revue quotidienne de 9 h.

## Niveaux de risque
- **Risque faible** (probabilité sous le seuil) : aucune action immédiate, suivi standard. La commande n'est toutefois pas garantie à l'heure.
- **Risque modéré** (probabilité entre le seuil et 0,50) : vérifier le délai limite d'expédition (`shipping_limit_days`) et planifier un rappel préventif au vendeur sous 24 heures.
- **Risque élevé** (probabilité >= 0,50 ou délai prévu dépassant la date promise de plus de 3 jours) : action prioritaire dans les deux heures suivant la revue de 9 h.

## Actions autorisées pour le responsable logistique
1. Consulter les facteurs SHAP affichés dans le tableau de bord pour identifier la cause principale (distance inter-États, charge vendeur élevée, délai promis trop court ou tension transporteur).
2. Ajuster la date promise avant expédition uniquement après validation humaine, avec une marge maximale de 5 jours ouvrés.
3. Contacter le vendeur ou le transporteur selon la cause identifiée.
4. Consigner l'action choisie dans le journal de suivi afin de mesurer l'effet réel et d'éviter un biais de rétroaction lors du réentraînement mensuel.
