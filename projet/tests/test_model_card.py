"""Tests de conformité de la fiche modèle, des ADR et de la version 1.0.0 (Séance 12 — TP10 Sprint 3)."""
import importlib.metadata

from olist_delay import __version__
from olist_delay.config import ROOT, get_settings

MODEL_CARD = ROOT / "docs" / "model_card.md"
ADR_SEUIL = ROOT / "docs" / "adr" / "004-seuil-par-le-cout.md"


def test_fiche_modele_et_adr_existent_sans_todo():
    assert MODEL_CARD.exists(), "docs/model_card.md est manquante"
    assert ADR_SEUIL.exists(), "docs/adr/004-seuil-par-le-cout.md est manquante"
    txt = MODEL_CARD.read_text(encoding="utf-8")
    assert "TODO" not in txt
    assert len(txt) > 800


def test_la_fiche_donne_le_seuil_du_code():
    txt = MODEL_CARD.read_text(encoding="utf-8")
    seuil_fr = f"{get_settings().threshold:.2f}".replace(".", ",")
    assert f"Seuil utilisé : {seuil_fr}" in txt


def test_installed_version_matches_the_code_and_model_card():
    assert __version__ == "1.0.0"
    assert importlib.metadata.version("olist-delay") == __version__
    txt = MODEL_CARD.read_text(encoding="utf-8")
    assert f"`{__version__}`" in txt
