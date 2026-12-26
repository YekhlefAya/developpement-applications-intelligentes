"""Extraction structurée d'un signalement logistique via LLM (style TP8, avec schéma JSON + retry).

Usage : python -m olist_delay.llm "Commande vers RJ bloquée au hub SP depuis 3 jours, client mécontent"
"""
from __future__ import annotations

import json
import sys
from collections.abc import Callable
from typing import Literal

import httpx
from pydantic import BaseModel, Field, ValidationError

from olist_delay.config import get_settings

LLM = Callable[[str], str]


class Signalement(BaseModel):
    """Formulaire structuré que le LLM doit remplir à partir d'un message logistique libre."""

    categorie: Literal[
        "retard_transporteur",
        "surcharge_vendeur",
        "colis_bloque",
        "adresse_invalide",
        "pic_saisonnier",
        "autre",
    ]
    etat_concerne: str = Field(default="inconnu", max_length=20)
    urgence: int = Field(ge=1, le=3)
    retard_estime_jours: float | None = Field(default=None, ge=0, le=120)
    action_suggeree: str = Field(min_length=3, max_length=300)


def ollama(consigne: str, schema: dict | None = None) -> str:
    """Envoie la consigne au serveur Ollama local et renvoie le texte de sa réponse."""
    s = get_settings()
    corps: dict = {
        "model": s.llm_model,
        "stream": False,
        "options": {"temperature": 0},
        "messages": [{"role": "user", "content": consigne}],
    }
    if schema is not None:
        corps["format"] = schema
    r = httpx.post(f"{s.llm_url}/api/chat", json=corps, timeout=120)
    r.raise_for_status()
    return r.json()["message"]["content"]


def ollama_signalement(consigne: str) -> str:
    """Appel réel à Ollama avec le schéma JSON de Signalement imposé."""
    return ollama(consigne, schema=Signalement.model_json_schema())


def extraire_signalement(message: str, llm: LLM) -> Signalement:
    """Demande au LLM de structurer un signalement logistique ; vérifie ; renvoie l'erreur une fois."""
    consigne = (
        "Extrais un signalement logistique de ce message en français. Réponds uniquement en JSON "
        "avec les champs categorie, etat_concerne (code État brésilien ou inconnu), "
        "urgence (1 à 3), retard_estime_jours (nombre ou null), action_suggeree.\n\n"
        f"{message}"
    )
    for tentative in range(2):
        brut = llm(consigne)
        try:
            return Signalement.model_validate_json(brut)
        except ValidationError as err:
            if tentative == 0:
                erreur = err.errors()[0]["msg"]
                consigne += (
                    f"\nRéponse invalide. Erreur détectée : {erreur}. "
                    "Corrige ta réponse et retourne uniquement un JSON valide."
                )
    raise ValueError("Le LLM n'a pas produit de JSON valide pour le signalement")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print('Usage : python -m olist_delay.llm "message de signalement logistique"')
        return 2
    sig = extraire_signalement(" ".join(argv), ollama_signalement)
    print(json.dumps(sig.model_dump(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
