# ADR 008 : réponses et citations

Date : 14/12/2026 · Heure 12:00  Fait par : Hajar Belhachmi

## Contexte
L'assistant MaintAI répond aux techniciens à partir des documents de l'atelier et doit indiquer d'où vient chaque réponse. Un modèle de 1,5 milliard de paramètres se trompe parfois : il faut décider combien de passages lui donner, à partir de quel cosinus on lui répond, et comment on vérifie ses citations.

## Options étudiées
1. k = 1 : consigne courte et réponse rapide, mais un seul passage manquant fait échouer la réponse.
2. k = 3 : plus de chances d'avoir le bon passage (hit@3, séance 10), mais le modèle peut mélanger deux passages.
3. Seuil SCORE_MIN à 0,45 : écarte davantage de questions hors corpus, mais perd de bonnes questions.
4. Seuil SCORE_MIN à 0,35 : garde toutes les bonnes questions mesurées, mais laisse passer certaines questions hors corpus.

## Décision
- **k = 3** morceaux par question.
- **SCORE_MIN = 0,35**, juste sous la plus faible bonne question mesurée (0,415). À 0,45, on perdait 2 bonnes questions. Les cosinus des deux familles se chevauchent (0,415 à 0,733 pour le corpus, 0,198 à 0,616 hors corpus) : aucun seuil ne les sépare, le seuil écarte seulement les questions sans rapport et la règle 2 de la consigne fait le reste.
- **Citations** : champ `sources: list[str]` obligatoire dans le schéma `Reponse` (sans valeur par défaut, le modèle ne le remplit pas). Chaque document est entouré de `<document source="...">`. Le code retire les sources que le LLM n'a pas reçues et les doublons.
- **Rien de pertinent** : aucun morceau au-dessus du seuil, JSON invalide ou plus aucune source vérifiable : l'assistant rend exactement « Je ne trouve pas la réponse dans les documents. » avec `sources = []`. Dans le premier cas le LLM n'est pas appelé (environ 3,5 s au lieu de 10 à 40 s).

Mesures de référence du polycopié (à remplacer par mes propres chiffres après le sprint 1) : sur 15 questions du corpus, 10 justes, 3 fausses mais citées, 2 abandons ; sur 5 questions hors corpus, 4 « Je ne trouve pas ».

## Conséquences
Les sources inventées sont arrêtées, mais pas les réponses fausses citées (3 sur 15) : une source citée prouve que le document a été donné au modèle, pas que la phrase est vraie. L'interface affiche la réponse avec ses sources, sans jamais agir à partir d'elle. Il faudra relire les réponses à la main, et réévaluer le seuil si le corpus ou le modèle d'embedding change.
