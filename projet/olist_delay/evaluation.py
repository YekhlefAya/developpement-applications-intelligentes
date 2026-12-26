"""Évaluation par matrice de confusion et choix du seuil d'alerte par le coût métier (Séance 12).

Coûts métier Olist (en reais brésiliens, R$) :
- Retard raté (faux négatif) : 150 R$ (remboursement partiel / bon d'achat, SAV et perte client).
- Fausse alerte (faux positif) : 20 R$ (temps opérateur pour vérifier et relancer vendeur/transporteur).

Usage :
    python -m olist_delay.evaluation
"""
from __future__ import annotations

import sys
from collections.abc import Iterable

import joblib
import pandas as pd

from olist_delay.config import ALL_FEATURES, get_settings
from olist_delay.data import temporal_split

COUT_RETARD_DEFAUT = 150.0
COUT_ALERTE_DEFAUT = 20.0
SEUILS_PAR_DEFAUT: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20))


def matrice_confusion(
    y_vrai: Iterable[int],
    proba: Iterable[float],
    seuil: float,
) -> dict[str, int]:
    """Calcule VP, FN, FP et VN pour un seuil donné (alerte si p >= seuil)."""
    vp = fn = fp = vn = 0
    for y, p in zip(y_vrai, proba, strict=True):
        alerte = float(p) >= seuil
        vrai = bool(y)
        if vrai and alerte:
            vp += 1
        elif vrai and not alerte:
            fn += 1
        elif not vrai and alerte:
            fp += 1
        else:
            vn += 1
    return {"vp": vp, "fn": fn, "fp": fp, "vn": vn}


def metriques(mc: dict[str, int]) -> dict[str, float]:
    """Calcule rappel, précision et F1 (0.0 si le dénominateur vaut 0, arrondis à 3 décimales)."""
    vp, fn, fp = mc["vp"], mc["fn"], mc["fp"]
    rappel = vp / (vp + fn) if (vp + fn) > 0 else 0.0
    precision = vp / (vp + fp) if (vp + fp) > 0 else 0.0
    f1 = 2 * precision * rappel / (precision + rappel) if (precision + rappel) > 0 else 0.0
    return {
        "rappel": round(rappel, 3),
        "precision": round(precision, 3),
        "f1": round(f1, 3),
    }


def cout(
    mc: dict[str, int],
    cout_retard: float = COUT_RETARD_DEFAUT,
    cout_alerte: float = COUT_ALERTE_DEFAUT,
) -> float:
    """Coût total des erreurs : FN * cout_retard + FP * cout_alerte."""
    return round(float(mc["fn"] * cout_retard + mc["fp"] * cout_alerte), 2)


def seuil_theorique(
    cout_retard: float = COUT_RETARD_DEFAUT,
    cout_alerte: float = COUT_ALERTE_DEFAUT,
) -> float:
    """Seuil bayésien optimal si les probabilités sont parfaitement calibrées."""
    total = cout_alerte + cout_retard
    if total <= 0:
        return 0.5
    return round(float(cout_alerte / total), 4)


def tableau_seuils(
    y_vrai: Iterable[int],
    proba: Iterable[float],
    cout_retard: float = COUT_RETARD_DEFAUT,
    cout_alerte: float = COUT_ALERTE_DEFAUT,
    seuils: Iterable[float] = SEUILS_PAR_DEFAUT,
) -> list[dict]:
    """Construit le tableau complet des seuils avec matrice de confusion, métriques et coût."""
    y_list = list(y_vrai)
    p_list = list(proba)
    lignes: list[dict] = []
    for seuil in seuils:
        mc = matrice_confusion(y_list, p_list, seuil)
        m = metriques(mc)
        lignes.append({
            "seuil": round(float(seuil), 2),
            **mc,
            **m,
            "cout": cout(mc, cout_retard=cout_retard, cout_alerte=cout_alerte),
        })
    return lignes


def meilleur_seuil(lignes: list[dict]) -> dict:
    """Retourne la ligne la moins chère (et, à coût égal, le seuil le plus élevé)."""
    if not lignes:
        raise ValueError("La liste de seuils ne peut pas être vide")
    return min(lignes, key=lambda r: (r["cout"], -r["seuil"]))


def main() -> int:
    s = get_settings()
    if not s.processed_path.exists() or not s.classifier_path.exists():
        print("Données ou modèle absents : lancez python -m olist_delay.train d'abord.")
        return 1

    df = pd.read_parquet(s.processed_path)
    _, _, test_df = temporal_split(df)
    clf = joblib.load(s.classifier_path)
    y_test = test_df["is_late"].to_numpy()
    p_test = clf.predict_proba(test_df[list(ALL_FEATURES)])[:, 1]

    lignes = tableau_seuils(y_test, p_test, cout_retard=s.cost_late, cout_alerte=s.cost_alert)
    best = meilleur_seuil(lignes)
    best_f1 = max(lignes, key=lambda r: (r["f1"], -r["cout"]))
    cout_sans_alerte = round(float(int(y_test.sum()) * s.cost_late), 2)

    print(
        f"Test temporel Olist ({len(y_test)} commandes, {int(y_test.sum())} retards) — "
        f"Coûts : retard raté = {s.cost_late:.0f} R$, fausse alerte = {s.cost_alert:.0f} R$"
    )
    print(f"Seuil théorique (probabilités calibrées) : {seuil_theorique(s.cost_late, s.cost_alert):.3f}")
    print(f"Baseline sans alerte                     : {cout_sans_alerte:,.0f} R$".replace(",", " "))
    print("-" * 82)
    header = (
        f"{'Seuil':>5} | {'VP':>4} {'FN':>4} {'FP':>5} {'VN':>5} | "
        f"{'Rappel':>6} {'Préc.':>6} {'F1':>6} | {'Coût (R$)':>10}"
    )
    print(header)
    print("-" * 82)
    for r in lignes:
        if r["seuil"] == best["seuil"]:
            marque = " <-- coût min"
        elif r["seuil"] == best_f1["seuil"]:
            marque = " <-- max F1"
        else:
            marque = ""
        print(
            f"{r['seuil']:5.2f} | {r['vp']:4d} {r['fn']:4d} {r['fp']:5d} {r['vn']:5d} | "
            f"{r['rappel']:6.3f} {r['precision']:6.3f} {r['f1']:6.3f} | {r['cout']:10.0f}{marque}"
        )
    print("-" * 82)
    print(
        f"Seuil retenu (coût minimal) : {best['seuil']:.2f} "
        f"(coût {best['cout']:.0f} R$, rappel {best['rappel']:.3f}, précision {best['precision']:.3f})"
    )
    print(
        f"Seuil meilleur F1           : {best_f1['seuil']:.2f} "
        f"(coût {best_f1['cout']:.0f} R$, F1 {best_f1['f1']:.3f})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
