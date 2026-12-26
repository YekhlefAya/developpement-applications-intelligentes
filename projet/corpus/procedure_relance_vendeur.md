# Procédure : relance vendeur en cas de surcharge

Lorsque les facteurs SHAP indiquent une forte charge vendeur (`seller_orders_7d` élevé) ou un taux de retard historique supérieur à 15 %, le responsable logistique applique la relance en trois étapes.

## Étapes de relance
1. Envoyer un message de confirmation d'expédition via le portail vendeur au moins 48 heures avant la date limite (`shipping_limit_date`).
2. Si le vendeur n'a pas confirmé la préparation sous 24 heures, effectuer un appel téléphonique en heures ouvrées (9 h à 18 h).
3. En cas de rupture temporaire de stock ou d'engorgement confirmé, proposer au client une nouvelle date réaliste ou une annulation sans frais.

## Règle d'équité
Le score du modèle sert exclusivement à prioriser les relances préventives. Il est strictement interdit d'utiliser la prédiction du modèle pour appliquer automatiquement une pénalité financière ou suspendre un vendeur.
