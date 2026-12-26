"""Détection de dérive des données et du taux d'alerte (niveau 3 de surveillance, style TP7).

Usage :
    python -m olist_delay.drift
    python -m olist_delay.drift --threshold 1.0
Code de sortie : 0 (normal), 1 (dérive détectée), 2 (données insuffisantes).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from olist_delay.config import get_settings


def mean_shift(reference_mean: float, reference_std: float, current: pd.Series) -> float:
    """Écart normalisé entre la moyenne observée et la référence d'entraînement (en écarts-types)."""
    if reference_std <= 0:
        return 0.0
    return abs(float(current.mean()) - float(reference_mean)) / float(reference_std)


def detect_drift(
    reference_stats: dict,
    current_df: pd.DataFrame,
    threshold: float = 1.0,
) -> dict:
    """Compare les commandes reçues aux statistiques de référence d'entraînement."""
    shifts: dict[str, float] = {}
    drifted: list[str] = []
    for col, stats in reference_stats.get("features", {}).items():
        if col not in current_df.columns or current_df[col].dropna().empty:
            continue
        s = mean_shift(stats["mean"], stats["std"], current_df[col].dropna().astype(float))
        shifts[col] = round(s, 2)
        if s >= threshold:
            drifted.append(col)

    ref_alert = float(reference_stats.get("reference_alert_rate", 0.10))
    cur_alert = float(current_df["is_late"].mean()) if "is_late" in current_df.columns else 0.0
    alert_gap = round(abs(cur_alert - ref_alert), 4)
    if alert_gap >= 0.15:
        drifted.append("alert_rate")

    return {
        "n_current": len(current_df),
        "n_reference": int(reference_stats.get("n_reference", 0)),
        "shifts": shifts,
        "reference_alert_rate": round(ref_alert, 4),
        "current_alert_rate": round(cur_alert, 4),
        "drifted": drifted,
    }


def load_predictions_log(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m olist_delay.drift")
    p.add_argument("--threshold", type=float, default=1.0, help="Seuil d'alerte en écarts-types")
    args = p.parse_args(sys.argv[1:] if argv is None else argv)

    s = get_settings()
    if not s.reference_stats_path.exists():
        print("Référence absente : lancez python -m olist_delay.train")
        return 2
    current = load_predictions_log(s.predictions_log)
    if len(current) < 10:
        print(f"Seulement {len(current)} prédictions journalisées (minimum 10 pour mesurer la dérive).")
        return 2

    ref = json.loads(s.reference_stats_path.read_text(encoding="utf-8"))
    report = detect_drift(ref, current, threshold=args.threshold)
    print(f"{report['n_current']} commandes reçues, comparées à {report['n_reference']} commandes de référence")
    for col, val in report["shifts"].items():
        status = "DÉRIVE" if col in report["drifted"] else "ok"
        print(f"  {col:<30} écart {val:5.2f}   {status}")
    print(
        f"  taux d'alerte : {report['current_alert_rate']:.1%} "
        f"(référence {report['reference_alert_rate']:.1%})"
    )
    if report["drifted"]:
        print(f"Dérive détectée sur : {', '.join(report['drifted'])}. Envisagez un réentraînement.")
        return 1
    print("Aucune dérive détectée.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
