"""Tests de l'évaluation par matrice de confusion et du seuil choisi par le coût (Séance 12)."""
import pytest

from olist_delay.evaluation import (
    cout,
    matrice_confusion,
    meilleur_seuil,
    metriques,
    seuil_theorique,
    tableau_seuils,
)


def test_matrice_confusion_et_bord_du_seuil():
    y_vrai = [1, 1, 0, 0, 1]
    proba = [0.8, 0.6, 0.6, 0.2, 0.59]
    mc = matrice_confusion(y_vrai, proba, seuil=0.6)
    assert mc == {"vp": 2, "fn": 1, "fp": 1, "vn": 1}


def test_metriques_cas_nominal_et_division_par_zero():
    m = metriques({"vp": 2, "fn": 1, "fp": 1, "vn": 1})
    assert m["rappel"] == pytest.approx(0.667, abs=1e-3)
    assert m["precision"] == pytest.approx(0.667, abs=1e-3)
    assert m["f1"] == pytest.approx(0.667, abs=1e-3)

    m_zero = metriques({"vp": 0, "fn": 0, "fp": 0, "vn": 5})
    assert m_zero == {"rappel": 0.0, "precision": 0.0, "f1": 0.0}


def test_cout_et_seuil_theorique():
    mc = {"vp": 488, "fn": 532, "fp": 3411, "vn": 14810}
    assert cout(mc, cout_retard=150.0, cout_alerte=20.0) == 148020.0
    assert seuil_theorique(150.0, 20.0) == pytest.approx(20.0 / 170.0, abs=1e-4)


def test_meilleur_seuil_egalite_prefere_seuil_plus_haut():
    lignes = [
        {"seuil": 0.40, "cout": 1000.0},
        {"seuil": 0.60, "cout": 800.0},
        {"seuil": 0.70, "cout": 800.0},
        {"seuil": 0.80, "cout": 900.0},
    ]
    best = meilleur_seuil(lignes)
    assert best["seuil"] == 0.70
    assert best["cout"] == 800.0


def test_tableau_seuils_complet():
    y_vrai = [1, 1, 0, 0, 0, 0]
    proba = [0.9, 0.65, 0.7, 0.3, 0.2, 0.1]
    lignes = tableau_seuils(y_vrai, proba, cout_retard=150.0, cout_alerte=20.0)
    assert len(lignes) == 19
    assert lignes[0]["seuil"] == 0.05
    assert lignes[-1]["seuil"] == 0.95
    best = meilleur_seuil(lignes)
    assert best["cout"] <= lignes[0]["cout"]
