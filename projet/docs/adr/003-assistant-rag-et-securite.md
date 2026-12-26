# ADR 003 : Assistant RAG logistique, citations obligatoires et défense en profondeur

Date : 20/12/2026 · Auteures : YEKHLEF Aya, SOUILI Wiam, ELAOUAZI Hafsa

## Contexte
En complément de la prédiction ML + SHAP, l'équipe a choisi d'ajouter l'assistant RAG optionnel (issu des TP8–TP9) afin d'aider le responsable logistique à consulter rapidement les procédures d'escalade, de relance vendeur et de communication client, et à structurer des signalements libres. Le corpus contient un contrat tarifaire confidentiel réservé à l'administrateur et peut recevoir des notes externes potentiellement piégées.

## Options étudiées
1. **Prompt libre sans vérification de sources ni rôles** : risque élevé d'hallucinations, de citations inventées et de fuite des tarifs transporteurs par injection directe.
2. **RAG contraint avec défense en profondeur (retenue)** :
   - Découpage en morceaux de 150 mots (chevauchement 30), `k = 3`, seuil cosinus `SCORE_MIN = 0,35` (évite d'appeler le LLM sur les questions hors sujet).
   - Modèles 100 % locaux via Ollama (`qwen3-embedding:0.6b` + `qwen2.5:1.5b`) : aucune donnée n'est envoyée vers un cloud tiers.
   - Schéma JSON `Reponse` avec `sources: list[str]` obligatoire (sans valeur par défaut), filtrage et dédoublonnage des sources en Python, repli systématique sur `PAS_TROUVE`.
   - Filtrage par rôle (`operateur` vs `admin`) **avant la recherche** via `<!-- acces: admin -->` et `-np.inf` dans `chercher()`.
   - Filtre anti-injection indirecte (`retirer_injections`) à l'indexation, retirant et journalisant la phrase piégée dans `note_transporteur_pic_saisonnier.md`.

## Décision
Nous retenons le **RAG contraint avec défense en profondeur en 5 couches** (indexation filtrée, contrôle d'accès en amont par rôle issu de la clé API, balises `<document>`, vérification du schéma JSON et des sources côté Python, affichage uniquement sans aucune action automatique).

## Conséquences
- **Mesures réelles vérifiées localement avec Ollama (`qwen3-embedding:0.6b` + `qwen2.5:1.5b`) :**
  - Indexation : **10 morceaux de 150 mots** (chevauchement 30), vecteurs de 1024 dimensions en **41 s**, avec retrait automatique de la phrase piégée de `note_transporteur_pic_saisonnier.md`.
  - Qualité de recherche : **`hit@3 = 0,90` (9/10 questions)** sur `rag_eval/questions.jsonl`.
  - Isolation des rôles vérifiée sur *« Quel est le tarif du Transporteur Express Sudeste ? »* : `--role operateur` → *« Je ne trouve pas la réponse dans les documents. »* (`Sources : aucune`) ; `--role admin` → *« Le tarif du Transporteur Express Sudeste est de 14,50 R$ par colis standard jusqu'à 2 kg. »* (`Sources : contrat_tarifs_transporteurs_2026.md`).
- **Fiabilité et sécurité :** zéro source inventée, isolation stricte de `contrat_tarifs_transporteurs_2026.md` pour le rôle `operateur`, et retrait automatique des injections connues lors de `/v1/reindex` (réservé à `admin`, code `403` pour un opérateur).
- **Limite assumée :** une source citée prouve que le document a été transmis au LLM mais ne garantit pas la fidélité absolue de la réponse ; les tests unitaires (`tests/test_llm_rag_security.py`) utilisent un faux LLM et un faux embedder pour tourner en CI sans Ollama.
