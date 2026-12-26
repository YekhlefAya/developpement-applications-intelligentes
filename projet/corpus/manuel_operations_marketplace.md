# Manuel des opérations logistiques de la marketplace

## Horaires et organisation
Le centre des opérations logistiques fonctionne du lundi au vendredi de 8 h à 19 h, et le samedi de 9 h à 13 h. La revue matinale des alertes de retard démarre à 9 h précises.

## Confidentialité et journaux
Les identifiants clients et vendeurs sont pseudonymisés. Les journaux de l'API (`logs/predictions.jsonl`) ne doivent jamais contenir de noms, d'adresses postales complètes, de clés API ni d'avis clients en texte libre.

## Incidents critiques
Un incident est classé critique (urgence 3) lorsqu'un blocage affecte plus de 50 commandes simultanément, un hub régional complet ou un colis contenant des produits fragiles de valeur supérieure à 1 000 R$. Les incidents critiques sont remontés au responsable d'exploitation sous 30 minutes.
