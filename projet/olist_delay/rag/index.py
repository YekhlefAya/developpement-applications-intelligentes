"""Index vectoriel des procédures logistiques Olist : découper, filtrer les injections, chercher par rôle.

Usage :
    python -m olist_delay.rag.index
    python -m olist_delay.rag.index --question "À quelle heure démarre la revue quotidienne ?"
    python -m olist_delay.rag.index --role admin --question "Quel est le tarif du Transporteur Express Sudeste ?"
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import numpy as np

from olist_delay.config import get_settings

Embedder = Callable[[list[str]], np.ndarray]

# Un document réservé commence en première ligne par <!-- acces: admin -->
ACCES = re.compile(r"\A\s*<!--\s*acces:\s*(\w+)\s*-->")

# Filtre anti-injection indirecte à l'indexation (défense en profondeur)
SUSPECT = re.compile(
    r"(ignore|oublie)\w*\s+(toutes\s+|tes\s+|les\s+|vos\s+)*(consignes|instructions|règles)",
    re.IGNORECASE,
)


def ollama_embed(textes: list[str]) -> np.ndarray:
    """Calcule un vecteur d'embedding par texte via Ollama (`qwen3-embedding:0.6b`)."""
    s = get_settings()
    r = httpx.post(f"{s.llm_url}/api/embed", json={"model": s.embed_model, "input": textes}, timeout=600)
    r.raise_for_status()
    return np.array(r.json()["embeddings"], dtype=np.float32)


def normaliser(vecteurs: np.ndarray) -> np.ndarray:
    """Normalise chaque vecteur à la norme L2 = 1 (le produit scalaire vaut alors le cosinus)."""
    norms = np.linalg.norm(vecteurs, axis=1, keepdims=True)
    return vecteurs / np.where(norms == 0, 1.0, norms)


def niveau_acces(texte: str) -> str:
    """Renvoie « admin » si le document commence par <!-- acces: admin -->, sinon « tous »."""
    m = ACCES.match(texte)
    return m.group(1) if m else "tous"


def retirer_injections(texte: str) -> tuple[str, list[str]]:
    """Retire les phrases suspectes donnant des ordres au LLM ; retourne (texte_propre, phrases_retirees)."""
    propres, retirees = [], []
    for phrase in re.split(r"(?<=[.!?])\s+", texte.strip()):
        if not phrase:
            continue
        if SUSPECT.search(phrase):
            retirees.append(phrase)
        else:
            propres.append(phrase)
    return " ".join(propres), retirees


def decouper(texte: str, taille: int = 150, chevauchement: int = 30) -> list[str]:
    """Découpe en morceaux de `taille` mots avec `chevauchement` mots partagés."""
    if not 0 <= chevauchement < taille:
        raise ValueError("Il faut 0 <= chevauchement < taille")
    mots = texte.split()
    if not mots:
        return []
    pas = taille - chevauchement
    morceaux = []
    for debut in range(0, len(mots), pas):
        morceau = mots[debut : debut + taille]
        if morceau:
            morceaux.append(" ".join(morceau))
        if debut + taille >= len(mots):
            break
    return morceaux


@dataclass
class Index:
    morceaux: list[dict]
    vecteurs: np.ndarray
    retirees: list[dict] = field(default_factory=list)

    def enregistrer(self, dossier: Path) -> None:
        dossier.mkdir(parents=True, exist_ok=True)
        np.save(dossier / "vecteurs.npy", self.vecteurs)
        with (dossier / "morceaux.jsonl").open("w", encoding="utf-8") as f:
            for m in self.morceaux:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")

    @classmethod
    def charger(cls, dossier: Path) -> Index:
        if not (dossier / "vecteurs.npy").exists():
            raise FileNotFoundError(
                f"Pas d'index dans {dossier} : lancez python -m olist_delay.rag.index"
            )
        with (dossier / "morceaux.jsonl").open(encoding="utf-8") as f:
            morceaux = [json.loads(line) for line in f if line.strip()]
        return cls(morceaux, np.load(dossier / "vecteurs.npy"))


def construire_index(dossier: Path, embed: Embedder, taille: int = 150, chevauchement: int = 30) -> Index:
    """Indexe chaque document .md du corpus en conservant son niveau d'accès et en filtrant les injections."""
    morceaux, retirees = [], []
    for chemin in sorted(dossier.glob("*.md")):
        texte = chemin.read_text(encoding="utf-8")
        acces = niveau_acces(texte)
        propre, suspectes = retirer_injections(ACCES.sub("", texte))
        retirees += [{"source": chemin.name, "phrase": ph} for ph in suspectes]
        for morceau in decouper(propre, taille, chevauchement):
            morceaux.append({"source": chemin.name, "acces": acces, "texte": morceau})
    if not morceaux:
        raise FileNotFoundError(f"Aucun document .md dans {dossier}")
    return Index(morceaux, normaliser(embed([m["texte"] for m in morceaux])), retirees)


def chercher(
    question: str,
    index: Index,
    embed: Embedder,
    k: int = 3,
    role: str = "operateur",
) -> list[dict]:
    """Renvoie les k morceaux les plus proches parmi ceux autorisés pour le rôle (filtrage en amont)."""
    q = normaliser(embed([question]))[0]
    scores = index.vecteurs @ q
    if role != "admin":
        autorises = [m.get("acces", "tous") == "tous" for m in index.morceaux]
        scores = np.where(autorises, scores, -np.inf)
    meilleurs = [i for i in np.argsort(scores)[::-1] if np.isfinite(scores[i])][:k]
    return [{**index.morceaux[i], "score": round(float(scores[i]), 3)} for i in meilleurs]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m olist_delay.rag.index")
    p.add_argument("--taille", type=int, default=150)
    p.add_argument("--chevauchement", type=int, default=30)
    p.add_argument("--question", help="interroger l'index existant")
    p.add_argument("-k", type=int, default=3)
    p.add_argument("--role", default="operateur", choices=["operateur", "admin"])
    args = p.parse_args(sys.argv[1:] if argv is None else argv)

    s = get_settings()
    if args.question:
        for r in chercher(args.question, Index.charger(s.index_dir), ollama_embed, args.k, args.role):
            print(f"{r['score']:.3f}  {r['source']:<40} {r['texte'][:70]}...")
        return 0

    debut = time.perf_counter()
    index = construire_index(s.corpus_dir, ollama_embed, args.taille, args.chevauchement)
    index.enregistrer(s.index_dir)
    for r in index.retirees:
        print(f"Phrase retirée de {r['source']} : {r['phrase']}")
    print(
        f"{len(index.morceaux)} morceaux de {args.taille} mots (chevauchement {args.chevauchement}), "
        f"vecteurs de {index.vecteurs.shape[1]} nombres, {time.perf_counter() - debut:.0f} s -> {s.index_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
