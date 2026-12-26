# ADR 004 — Choix du seuil d'alerte par le coût métier

- **Statut :** Accepté
- **Date :** 2026-12-26
- **Auteures :** YEKHLEF Aya, SOUILI Wiam, ELAOUAZI Hafsa

## Contexte

Le classifieur `hybrid` (`LogisticRegression(C=0.5, class_weight="balanced")`, zéro SMOTE) produit un score de risque compris entre 0 et 1 pour chaque commande Olist à l'instant de l'achat. Sur le jeu de test temporel strict (19 241 commandes réelles entre mai et août 2018, dont 1 020 retards, soit 5,3 % de taux de base), le modèle « ne jamais alerter » atteint **94,7 % d'exactitude**, mais rate 100 % des retards.

Il faut fixer un seuil de décision en tenant compte du **coût asymétrique des deux erreurs** pour la marketplace :

- **Retard raté (faux négatif, FN) : 150 R$** — coût moyen d'un retard non anticipé (panier moyen Olist ~150 R$, risque d'avis 1 étoile, ticket SAV, bon d'achat ou perte client).
- **Fausse alerte (faux positif, FP) : 20 R$** — coût opérationnel d'une vérification manuelle et d'une relance préventive vendeur/transporteur par l'équipe logistique.

## Options étudiées (jeu de test temporel, 19 241 commandes)

| Option | Seuil | VP | FN | FP | Rappel | Précision | F1 | Coût total (R$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline « jamais d'alerte » | 1,00 | 0 | 1 020 | 0 | 0,0 % | 0,0 % | 0,000 | 153 000 R$ |
| Seuil naïf par défaut (`0,50`) | 0,50 | 775 | 245 | 6 381 | 76,0 % | 10,8 % | 0,190 | 164 370 R$ |
| Seuil du meilleur F1 (`0,55`) | 0,55 | 663 | 357 | 4 779 | 65,0 % | 12,2 % | **0,205** | 149 130 R$ |
| **Seuil du coût minimal (`0,60`)** | **0,60** | **488** | **532** | **3 411** | **47,8 %** | **12,5 %** | 0,198 | **148 020 R$** |
| Seuil prudent (`0,65`) | 0,65 | 344 | 676 | 2 426 | 33,7 % | 12,4 % | 0,182 | 149 920 R$ |

### Pourquoi le seuil théorique (`0,118`) diffère du seuil retenu (`0,60`) ?

La formule bayésienne donne :

$$p^* = \frac{c_{\text{alerte}}}{c_{\text{alerte}} + c_{\text{retard}}} = \frac{20}{20 + 150} = 0{,}118$$

Cette formule suppose des probabilités calibrées sur le taux de base réel (5,3 %). Or notre classifieur emploie `class_weight="balanced"` (voir [ADR 001](001-traitement-desequilibre-sans-smote.md)) pour compenser le déséquilibre des classes sans recourir à SMOTE : les scores de sortie sont donc décalés vers la droite par rapport aux probabilités brutes. L'évaluation empirique du coût par `python -m olist_delay.evaluation` reste donc la référence exacte et désigne **`0,60`**.

## Décision

Nous fixons le seuil par défaut à **`0,60`** (`OLIST_THRESHOLD = 0.60` dans `olist_delay/config.py`).

## Conséquences

- **Économie directe** : **148 020 R$** sur la période de test, soit **16 350 R$ économisés** par rapport au seuil naïf 0,50, **4 980 R$** de moins que l'absence d'alertes, et **1 110 R$** de moins que le seuil du meilleur F1 (0,55).
- **Charge opérationnelle maîtrisée** : **1 368 fausses alertes évitées** par rapport à 0,55 (20,3 % d'alertes contre 28,3 %), ce qui rend la revue quotidienne de 9 h soutenable.
- **Critères d'acceptation tous validés** : rappel = **47,8 %** ($\ge 40\ \%$) et précision = **12,5 %** ($\ge 10\ \%$).
- **Évolutivité** : si les coûts unitaires évoluent (ex. automatisation des relances abaissant $c_{\text{alerte}}$ à 10 R$), il suffit de relancer `python -m olist_delay.evaluation` et d'ajuster `OLIST_THRESHOLD`.
