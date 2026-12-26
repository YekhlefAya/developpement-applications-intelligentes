"""Évaluation hit@k de la recherche sémantique sur rag_eval/questions.jsonl."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from olist_delay.config import ROOT, get_settings
from olist_delay.rag.index import Embedder, Index, chercher, ollama_embed

QUESTIONS = ROOT / "rag_eval" / "questions.jsonl"


def charger_questions(chemin: Path = QUESTIONS) -> list[dict]:
    with chemin.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def est_trouve(question: dict, resultats: list[dict]) -> bool:
    attendu = question["attendu"].lower()
    return any(r["source"] == question["source"] and attendu in r["texte"].lower() for r in resultats)


def hit_at_k(questions: list[dict], index: Index, embed: Embedder, k: int = 3) -> tuple[float, list[str]]:
    ratees = [q["question"] for q in questions if not est_trouve(q, chercher(q["question"], index, embed, k))]
    return 1 - len(ratees) / len(questions), ratees


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m olist_delay.rag.evaluate")
    p.add_argument("-k", type=int, default=3)
    args = p.parse_args(sys.argv[1:] if argv is None else argv)
    questions = charger_questions()
    score, ratees = hit_at_k(questions, Index.charger(get_settings().index_dir), ollama_embed, args.k)
    print(f"hit@{args.k} = {score:.2f} ({len(questions) - len(ratees)}/{len(questions)} questions)")
    for q in ratees:
        print(f"  ratée : {q}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
