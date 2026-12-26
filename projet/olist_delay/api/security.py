"""Authentification par clé API (X-API-Key) et autorisation par rôles : operateur ou admin."""
from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from olist_delay.config import get_settings


def require_api_key(x_api_key: str | None = Header(default=None)) -> str:
    """Vérifie la clé API (temps constant) et renvoie le rôle associé : admin ou operateur."""
    s = get_settings()
    if s.api_key is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="OLIST_API_KEY n'est pas configurée sur le serveur",
        )
    if x_api_key is not None and s.admin_key is not None and secrets.compare_digest(x_api_key, s.admin_key):
        return "admin"
    if x_api_key is not None and secrets.compare_digest(x_api_key, s.api_key):
        return "operateur"
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Clé API absente ou invalide")


def require_admin(role: Annotated[str, Depends(require_api_key)]) -> str:
    """Autorisation : réservé au rôle admin (403 sinon)."""
    if role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Accès réservé à l'administrateur")
    return role
