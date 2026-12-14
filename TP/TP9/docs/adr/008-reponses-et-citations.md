# ADR 008 : réponses de l'assistant, seuil de pertinence et citations

Date : 14/12/2026 · Auteure : YEKHLEF Aya

## Contexte
L'assistant RAG de MaintAI interroge un petit modèle local (`qwen2.5:1.5b`, sur CPU sans carte graphique) à partir des morceaux retrouvés par `qwen3-embedding:0.6b` dans les 18 documents de maintenance (23 morceaux de 150 mots). L'atelier impose deux contraintes fortes : une réponse doit toujours indiquer ses documents sources sans jamais en inventer, et l'assistant doit refuser de répondre lorsqu'aucun passage pertinent n'existe, tout en gardant un temps de réponse raisonnable.

## Options étudiées

Mesures réalisées localement sur `qwen3-embedding:0.6b` + `qwen2.5:1.5b` (10 questions évaluées à la main : 5 de `rag_eval/questions.jsonl` et 5 de `rag_eval/hors_corpus.jsonl`) :

- **5 questions du corpus :** 3 justes, 1 fausse mais citée (chiffons pleins d'huile confondus avec les huiles usagées dans `manuel_atelier.md`), 1 abandon (« Je ne trouve pas » sur la pression d'air de 6 bar). Meilleur cosinus par question : **0,430 à 0,735** (durée : 17,1 à 45,5 s).
- **5 questions hors corpus :** 4 « Je ne trouve pas » justes, 1 fausse mais citée (durée de vie de batterie confondue avec la durée de charge de 8 h). Meilleur cosinus par question : **0,200** (capitale du Maroc, 2,72 s), **0,342** (directeur de l'usine, 2,70 s), **0,393** (roulement 6205 en rôle technicien, 18,99 s), **0,488** (batterie chariot, 12,70 s), **0,617** (couple de serrage presse 3, 16,70 s).

1. **Nombre de morceaux `k` :**
   - `k = 1` : consigne courte et rapide, mais risque élevé de rater le bon passage (`hit@1` bien inférieur à `hit@3` ; par ex. `notice_compresseur.md` arrive 2e à `0,465` derrière `rapport_incident_2024_07.md` à `0,475`).
   - **`k = 3` (retenu)** : environ 450 mots de contexte (3 × 150 mots), conserve le bon passage dans le top 3 tout en restant gérable par `qwen2.5:1.5b`.
   - `k = 5` ou plus : surcharge le petit modèle, allonge la latence sur CPU (> 45 s) et augmente les mélanges entre passages.

2. **Seuil de similarité `SCORE_MIN` :**
   - Aucun seuil (`0,0`) : même les questions sans aucun rapport (« capitale du Maroc », cosinus `0,200`) déclenchent un appel inutile au LLM de 15 à 30 s.
   - Seuil élevé (`0,45`) : écarterait de vraies questions du corpus comme les chiffons gras (`0,430`) sans bloquer pour autant les questions hors corpus contenant du vocabulaire d'atelier (`0,488` et `0,617`).
   - **`SCORE_MIN = 0,35` (retenu)** : placé sous la plus faible question du corpus (`0,430`). Il filtre immédiatement les questions totalement hors sujet (`0,200` et `0,342`) en **2,7 s** sans appeler le LLM, et laisse la règle 2 de la consigne traiter la zone de chevauchement (`0,393`–`0,617`).

3. **Format des citations et comportement quand rien n'est trouvé :**
   - Texte libre demandant des citations dans le prompt : le modèle peut inventer des noms de fichiers ou oublier les sources.
   - Schéma JSON avec `sources: list[str] = []` (optionnel) : en décodage contraint, `qwen2.5:1.5b` s'arrête après `reponse` et laisse `sources` vide, faisant rejeter toutes les réponses.
   - **Schéma JSON imposé avec `sources: list[str]` obligatoire + filtrage Python + repli `PAS_TROUVE` (retenu)** : `Reponse.model_json_schema()["required"] == ["reponse", "sources"]` force le modèle à citer, puis le code Python retire toute source absente des morceaux donnés (`dict.fromkeys` pour dédoublonner en gardant l'ordre). Si aucun morceau n'atteint `SCORE_MIN`, si le JSON est invalide (`ValidationError`), si le modèle répond `PAS_TROUVE`, ou s'il ne reste aucune source vérifiable, l'assistant renvoie exactement : `Reponse(reponse="Je ne trouve pas la réponse dans les documents.", sources=[])`.

## Décision
Nous retenons **`k = 3`**, **`SCORE_MIN = 0,35`**, les passages balisés `<document source="...">...</document>`, un **schéma JSON `Reponse` où `sources` est obligatoire** avec vérification et dédoublonnage des sources côté Python, et un **repli systématique sur `PAS_TROUVE` (`sources = []`)** dès qu'aucun passage pertinent ou aucune source vérifiable n'est disponible.

La raison principale est la fiabilité en atelier : un technicien ne doit jamais recevoir une réponse appuyée sur une source inventée, ni attendre 30 secondes pour une question sans rapport, tout en acceptant une latence de 15 à 45 s sur CPU pour les vraies questions techniques.

## Conséquences
- **Ce que cela facilite :** zéro source inventée (garanti par le code), réponse rapide (~2,7 s) sur les questions clairement hors sujet, et format structuré directement exploitable par l'API (`/v1/question`) et l'interface Streamlit.
- **Ce que cela rend plus difficile :** la vérification des sources ne garantit pas la fidélité sémantique ; nous avons mesuré 2 réponses fausses mais citées sur 10 questions (mélange de deux phrases dans `manuel_atelier.md` pour les chiffons, et confusion durée de charge / durée de vie pour la batterie), ainsi que 1 faux abandon sur 5 questions du corpus (pression de 6 bar).
- **Ce qu'il faudra surveiller :** la latence sur CPU (jusqu'à 45,5 s sur la première question longue), le taux de réponses fausses mais citées sur un jeu d'évaluation plus grand, et un éventuel réajustement de `SCORE_MIN` si le corpus ou le modèle d'embedding change.
