"""Construction des variables connues à l'achat (partagée entraînement et API).

Toutes les statistiques historiques (vendeur, route, tension marketplace) sont
calculées de manière strictement causale : seules les commandes déjà livrées
AVANT la date d'achat de la commande courante sont utilisées (zéro fuite temporelle).
"""
from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from olist_delay.config import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES

# Jours fériés fédéraux officiels du Brésil (2016-2019, source calendrier officiel brésilien)
BRAZIL_HOLIDAYS: frozenset[date] = frozenset({
    # 2016
    date(2016, 1, 1), date(2016, 2, 9), date(2016, 3, 25), date(2016, 4, 21),
    date(2016, 5, 1), date(2016, 5, 26), date(2016, 9, 7), date(2016, 10, 12),
    date(2016, 11, 2), date(2016, 11, 15), date(2016, 12, 25),
    # 2017
    date(2017, 1, 1), date(2017, 2, 28), date(2017, 4, 14), date(2017, 4, 21),
    date(2017, 5, 1), date(2017, 6, 15), date(2017, 9, 7), date(2017, 10, 12),
    date(2017, 11, 2), date(2017, 11, 15), date(2017, 12, 25),
    # 2018
    date(2018, 1, 1), date(2018, 2, 13), date(2018, 3, 30), date(2018, 4, 21),
    date(2018, 5, 1), date(2018, 5, 31), date(2018, 9, 7), date(2018, 10, 12),
    date(2018, 11, 2), date(2018, 11, 15), date(2018, 12, 25),
    # 2019 (pour tests/simulations futurs)
    date(2019, 1, 1), date(2019, 3, 5), date(2019, 4, 19), date(2019, 4, 21),
    date(2019, 5, 1), date(2019, 6, 20), date(2019, 9, 7), date(2019, 10, 12),
    date(2019, 11, 2), date(2019, 11, 15), date(2019, 12, 25),
})

# Coordonnées approximatives des capitales des 27 États brésiliens (repli si code postal absent)
STATE_CENTROIDS: dict[str, tuple[float, float]] = {
    "AC": (-9.97, -67.81), "AL": (-9.66, -35.74), "AM": (-3.12, -60.02),
    "AP": (0.03, -51.07), "BA": (-12.97, -38.50), "CE": (-3.73, -38.52),
    "DF": (-15.79, -47.88), "ES": (-20.32, -40.34), "GO": (-16.68, -49.26),
    "MA": (-2.53, -44.30), "MG": (-19.92, -43.94), "MS": (-20.47, -54.62),
    "MT": (-15.60, -56.10), "PA": (-1.46, -48.50), "PB": (-7.12, -34.86),
    "PE": (-8.05, -34.88), "PI": (-5.09, -42.80), "PR": (-25.43, -49.27),
    "RJ": (-22.91, -43.17), "RN": (-5.79, -35.21), "RO": (-8.76, -63.90),
    "RR": (2.82, -60.67), "RS": (-30.03, -51.23), "SC": (-27.60, -48.55),
    "SE": (-10.95, -37.07), "SP": (-23.55, -46.63), "TO": (-10.18, -48.33),
}

_HOLIDAY_ORD = np.array(sorted(d.toordinal() for d in BRAZIL_HOLIDAYS), dtype=np.int64)


def haversine_km(
    lat1: np.ndarray | float,
    lon1: np.ndarray | float,
    lat2: np.ndarray | float,
    lon2: np.ndarray | float,
) -> np.ndarray | float:
    """Distance géodésique en kilomètres entre deux points (degrés décimaux)."""
    r = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlambda / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def count_brazil_holidays(start_dates: pd.Series, end_dates: pd.Series) -> np.ndarray:
    """Nombre de jours fériés brésiliens tombant entre la date d'achat et la date promise."""
    s_ord = start_dates.dt.date.map(date.toordinal).to_numpy(dtype=np.int64)
    e_ord = end_dates.dt.date.map(date.toordinal).to_numpy(dtype=np.int64)
    left = np.searchsorted(_HOLIDAY_ORD, s_ord, side="left")
    right = np.searchsorted(_HOLIDAY_ORD, e_ord, side="right")
    return np.maximum(right - left, 0).astype(np.float64)


def _count_holidays_scalar(purchase_dt: datetime, estimated_days: float) -> float:
    start_d = purchase_dt.date()
    end_d = start_d + timedelta(days=max(round(estimated_days), 0))
    s_ord = start_d.toordinal()
    e_ord = end_d.toordinal()
    return float(max(int(np.searchsorted(_HOLIDAY_ORD, e_ord, side="right"))
                     - int(np.searchsorted(_HOLIDAY_ORD, s_ord, side="left")), 0))


def _causal_group_stats(
    df: pd.DataFrame,
    group_col: str,
    prior_late: float,
    prior_days: float,
    smoothing: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Statistiques historiques causales par groupe (commandes livrées AVANT la date d'achat).

    Retourne (past_orders, smoothed_late_rate, smoothed_mean_days) alignés sur l'index de `df`.
    """
    n = len(df)
    out_orders = np.zeros(n, dtype=np.float64)
    out_late = np.full(n, prior_late, dtype=np.float64)
    out_days = np.full(n, prior_days, dtype=np.float64)

    purch_ns = df["order_purchase_timestamp"].astype("int64").to_numpy()
    deliv_ns = df["order_delivered_customer_date"].astype("int64").to_numpy()
    late_arr = df["is_late"].to_numpy(dtype=np.float64)
    days_arr = df["delivery_days"].to_numpy(dtype=np.float64)

    for _, idx in df.groupby(group_col, sort=False).indices.items():
        if len(idx) <= 1:
            continue
        # Tri des livraisons du groupe par date de livraison réelle
        d_order = idx[np.argsort(deliv_ns[idx], kind="mergesort")]
        d_times = deliv_ns[d_order]
        cum_late = np.cumsum(late_arr[d_order])
        cum_days = np.cumsum(days_arr[d_order])

        # Pour chaque achat dans le groupe, compter les livraisons strictement antérieures
        p_times = purch_ns[idx]
        pos = np.searchsorted(d_times, p_times, side="left")  # nb de livraisons < p_time
        has_hist = pos > 0
        out_orders[idx] = pos.astype(np.float64)
        if np.any(has_hist):
            k = pos[has_hist]
            c_late = cum_late[k - 1]
            c_days = cum_days[k - 1]
            out_late[idx[has_hist]] = (c_late + smoothing * prior_late) / (k + smoothing)
            out_days[idx[has_hist]] = (c_days + smoothing * prior_days) / (k + smoothing)

    return out_orders, out_late, out_days


def _causal_seller_workload(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Nombre de commandes reçues par le vendeur sur les 7 et 30 jours précédant l'achat."""
    n = len(df)
    ord_7d = np.zeros(n, dtype=np.float64)
    ord_30d = np.zeros(n, dtype=np.float64)
    purch_ns = df["order_purchase_timestamp"].astype("int64").to_numpy()
    ns_7d = int(7 * 86400 * 1e9)
    ns_30d = int(30 * 86400 * 1e9)

    for _, idx in df.groupby("seller_id", sort=False).indices.items():
        if len(idx) <= 1:
            continue
        p_order = idx[np.argsort(purch_ns[idx], kind="mergesort")]
        p_times = purch_ns[p_order]
        right = np.searchsorted(p_times, p_times, side="left")
        left_7 = np.searchsorted(p_times, p_times - ns_7d, side="left")
        left_30 = np.searchsorted(p_times, p_times - ns_30d, side="left")
        ord_7d[p_order] = (right - left_7).astype(np.float64)
        ord_30d[p_order] = (right - left_30).astype(np.float64)

    return ord_7d, ord_30d


def _causal_market_recent_late_rate(
    df: pd.DataFrame,
    prior_late: float,
    window_days: int = 14,
    smoothing: float = 50.0,
) -> np.ndarray:
    """Taux de retard global observé sur les commandes livrées dans les `window_days` avant l'achat."""
    purch_ns = df["order_purchase_timestamp"].astype("int64").to_numpy()
    deliv_ns = df["order_delivered_customer_date"].astype("int64").to_numpy()
    late_arr = df["is_late"].to_numpy(dtype=np.float64)

    order = np.argsort(deliv_ns, kind="mergesort")
    d_times = deliv_ns[order]
    cum_late = np.concatenate([[0.0], np.cumsum(late_arr[order])])

    win_ns = int(window_days * 86400 * 1e9)
    right = np.searchsorted(d_times, purch_ns, side="left")
    left = np.searchsorted(d_times, purch_ns - win_ns, side="left")
    counts = (right - left).astype(np.float64)
    lates = cum_late[right] - cum_late[left]
    return (lates + smoothing * prior_late) / (counts + smoothing)


def add_engineered_features(
    df: pd.DataFrame,
    prior_late: float | None = None,
    prior_days: float | None = None,
) -> pd.DataFrame:
    """Enrichit un DataFrame de commandes livrées avec toutes les variables connues à l'achat."""
    out = df.copy()
    p_late = float(out["is_late"].mean()) if prior_late is None else float(prior_late)
    p_days = float(out["delivery_days"].mean()) if prior_days is None else float(prior_days)

    # Ratios et dimensions colis
    out["price"] = out["price"].astype(float).clip(lower=0.01)
    out["freight_value"] = out["freight_value"].astype(float).clip(lower=0.0)
    out["freight_ratio"] = out["freight_value"] / (out["price"] + 1.0)
    out["product_weight_g"] = out["product_weight_g"].astype(float).fillna(500.0).clip(lower=1.0)
    out["product_volume_cm3"] = out["product_volume_cm3"].astype(float).fillna(2000.0).clip(lower=1.0)
    out["product_density"] = out["product_weight_g"] / out["product_volume_cm3"]

    # Délais connus à l'achat
    out["estimated_days"] = (
        (out["order_estimated_delivery_date"] - out["order_purchase_timestamp"]).dt.total_seconds() / 86400.0
    ).clip(lower=1.0)
    out["shipping_limit_days"] = (
        (out["shipping_limit_date"] - out["order_purchase_timestamp"]).dt.total_seconds() / 86400.0
    ).fillna(5.0).clip(lower=0.5, upper=60.0)

    # Géographie et distance Haversine
    out["same_state"] = (out["seller_state"] == out["customer_state"]).astype(np.float64)
    out["same_city"] = (
        out["seller_city"].fillna("").str.lower() == out["customer_city"].fillna("").str.lower()
    ).astype(np.float64)
    out["distance_km"] = out["distance_km"].astype(float).clip(lower=0.0)
    out["estimated_days_per_1000km"] = out["estimated_days"] / (out["distance_km"] / 1000.0 + 0.1)

    # Calendrier et jours fériés réels du Brésil
    ts = out["order_purchase_timestamp"]
    out["purchase_month"] = ts.dt.month.astype(np.float64)
    out["purchase_dayofweek"] = ts.dt.dayofweek.astype(np.float64)
    out["purchase_hour"] = ts.dt.hour.astype(np.float64)
    out["is_weekend"] = (ts.dt.dayofweek >= 5).astype(np.float64)
    out["is_black_friday_week"] = (
        (ts.dt.month == 11) & (ts.dt.day >= 20) & (ts.dt.day <= 30)
    ).astype(np.float64)
    out["holidays_in_window"] = count_brazil_holidays(ts, out["order_estimated_delivery_date"])

    # Historiques strictement causaux (zéro fuite temporelle)
    out["route"] = out["seller_state"].astype(str) + "_" + out["customer_state"].astype(str)
    s_ord, s_late, _ = _causal_group_stats(out, "seller_id", prior_late=p_late, prior_days=p_days, smoothing=10.0)
    r_ord, r_late, r_days = _causal_group_stats(out, "route", prior_late=p_late, prior_days=p_days, smoothing=20.0)
    w7, w30 = _causal_seller_workload(out)
    mkt_14d = _causal_market_recent_late_rate(out, prior_late=p_late, window_days=14, smoothing=50.0)

    out["seller_past_orders"] = s_ord
    out["seller_past_late_rate"] = s_late
    out["seller_orders_7d"] = w7
    out["seller_orders_30d"] = w30
    out["route_past_orders"] = r_ord
    out["route_past_late_rate"] = r_late
    out["route_past_mean_days"] = r_days
    out["market_recent_late_rate_14d"] = mkt_14d
    out["estimated_vs_route_days"] = out["estimated_days"] - out["route_past_mean_days"]

    # Nettoyage des catégories
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].fillna("unknown").astype(str)

    return out


def extract_serving_priors(train_df: pd.DataFrame) -> dict:
    """Extrait les tables de référence (routes, taux récents) à partir du jeu d'entraînement pour l'API."""
    global_late = float(train_df["is_late"].mean())
    global_days = float(train_df["delivery_days"].mean())
    recent_cutoff = train_df["order_delivered_customer_date"].max() - pd.Timedelta(days=14)
    recent_slice = train_df[train_df["order_delivered_customer_date"] >= recent_cutoff]
    recent_late = float(recent_slice["is_late"].mean()) if len(recent_slice) >= 20 else global_late

    routes: dict[str, dict[str, float]] = {}
    smoothing = 20.0
    for route, grp in train_df.groupby("route"):
        cnt = float(len(grp))
        routes[str(route)] = {
            "orders": cnt,
            "late_rate": round(float((grp["is_late"].sum() + smoothing * global_late) / (cnt + smoothing)), 5),
            "mean_days": round(
                float((grp["delivery_days"].sum() + smoothing * global_days) / (cnt + smoothing)),
                3,
            ),
        }

    return {
        "global_late_rate": round(global_late, 5),
        "global_mean_days": round(global_days, 3),
        "market_recent_late_rate_14d": round(recent_late, 5),
        "routes": routes,
    }


def build_single_order_features(order: dict, priors: dict) -> pd.DataFrame:
    """Construit exactement les 32 variables d'entrée pour une commande reçue par l'API ou la CLI."""
    seller_state = str(order["seller_state"]).upper()
    customer_state = str(order["customer_state"]).upper()
    route = f"{seller_state}_{customer_state}"

    price = max(float(order["price"]), 0.01)
    freight = max(float(order["freight_value"]), 0.0)
    weight = max(float(order["product_weight_g"]), 1.0)
    volume = max(float(order["product_volume_cm3"]), 1.0)
    est_days = max(float(order["estimated_days"]), 1.0)
    ship_limit = float(order.get("shipping_limit_days", 5.0))

    if order.get("distance_km") is not None:
        dist = max(float(order["distance_km"]), 0.0)
    else:
        lat1, lon1 = STATE_CENTROIDS.get(seller_state, (-23.55, -46.63))
        lat2, lon2 = STATE_CENTROIDS.get(customer_state, (-23.55, -46.63))
        dist = float(haversine_km(lat1, lon1, lat2, lon2))

    raw_ts = order.get("purchase_timestamp")
    if isinstance(raw_ts, str):
        ts = datetime.fromisoformat(raw_ts.replace("Z", "+00:00")).replace(tzinfo=None)
    elif isinstance(raw_ts, datetime):
        ts = raw_ts.replace(tzinfo=None)
    else:
        ts = datetime(2018, 6, 15, 14, 0)

    route_info = priors.get("routes", {}).get(route, {})
    global_late = float(priors.get("global_late_rate", 0.068))
    global_days = float(priors.get("global_mean_days", 12.0))
    route_orders = float(route_info.get("orders", 0.0))
    route_late = float(route_info.get("late_rate", global_late))
    route_days = float(route_info.get("mean_days", global_days))
    raw_mkt = order.get("market_recent_late_rate_14d")
    mkt_recent = float(
        raw_mkt if raw_mkt is not None else priors.get("market_recent_late_rate_14d", global_late)
    )

    seller_past_orders = float(order.get("seller_past_orders", 20.0))
    seller_past_late = float(order.get("seller_past_late_rate", global_late))

    row = {
        "price": price,
        "freight_value": freight,
        "freight_ratio": freight / (price + 1.0),
        "n_items": float(order.get("n_items", 1)),
        "n_sellers": float(order.get("n_sellers", 1)),
        "product_weight_g": weight,
        "product_volume_cm3": volume,
        "product_density": weight / volume,
        "estimated_days": est_days,
        "shipping_limit_days": ship_limit,
        "distance_km": dist,
        "estimated_days_per_1000km": est_days / (dist / 1000.0 + 0.1),
        "same_state": float(seller_state == customer_state),
        "same_city": float(bool(order.get("same_city", False))),
        "purchase_month": float(ts.month),
        "purchase_dayofweek": float(ts.weekday()),
        "purchase_hour": float(ts.hour),
        "is_weekend": float(ts.weekday() >= 5),
        "is_black_friday_week": float(ts.month == 11 and 20 <= ts.day <= 30),
        "holidays_in_window": _count_holidays_scalar(ts, est_days),
        "seller_past_orders": seller_past_orders,
        "seller_past_late_rate": seller_past_late,
        "seller_orders_7d": float(order.get("seller_orders_7d", 3.0)),
        "seller_orders_30d": float(order.get("seller_orders_30d", 12.0)),
        "route_past_orders": route_orders,
        "route_past_late_rate": route_late,
        "route_past_mean_days": route_days,
        "market_recent_late_rate_14d": mkt_recent,
        "estimated_vs_route_days": est_days - route_days,
        "seller_state": seller_state,
        "customer_state": customer_state,
        "product_category_name": str(order.get("product_category_name") or "unknown"),
    }
    frame = pd.DataFrame([row])
    for col in NUMERIC_FEATURES:
        frame[col] = frame[col].astype(float)
    for col in CATEGORICAL_FEATURES:
        frame[col] = frame[col].astype(str)
    return frame[list(ALL_FEATURES)]
