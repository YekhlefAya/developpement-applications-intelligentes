"""Olist Logistique — Interface client de suivi et d'anticipation des retards de livraison.

Thème clair, sobre et orienté métier :
- Authentification automatique côté serveur depuis .env (sans ressaisie manuelle)
- Zéro émoji, zéro jargon technique, libellés français complets
Lancement : python -m streamlit run ui/app.py
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import altair as alt
import httpx
import pandas as pd
import pydeck as pdk
import streamlit as st

from olist_delay.client import APIError, OlistClient
from olist_delay.config import BRAZIL_STATES, get_settings
from olist_delay.data import temporal_split
from olist_delay.drift import detect_drift, load_predictions_log
from olist_delay.features import STATE_CENTROIDS

st.set_page_config(
    page_title="Olist Logistique — Suivi des livraisons",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Constantes métier lisibles (aucun code technique brut affiché à l'utilisateur) ---
STATE_NAMES: dict[str, str] = {
    "AC": "Acre",
    "AL": "Alagoas",
    "AM": "Amazonas",
    "AP": "Amapá",
    "BA": "Bahia",
    "CE": "Ceará",
    "DF": "District Fédéral",
    "ES": "Espírito Santo",
    "GO": "Goiás",
    "MA": "Maranhão",
    "MG": "Minas Gerais",
    "MS": "Mato Grosso do Sul",
    "MT": "Mato Grosso",
    "PA": "Pará",
    "PB": "Paraíba",
    "PE": "Pernambuco",
    "PI": "Piauí",
    "PR": "Paraná",
    "RJ": "Rio de Janeiro",
    "RN": "Rio Grande do Norte",
    "RO": "Rondônia",
    "RR": "Roraima",
    "RS": "Rio Grande do Sul",
    "SC": "Santa Catarina",
    "SE": "Sergipe",
    "SP": "São Paulo",
    "TO": "Tocantins",
}

CATEGORY_OPTIONS: list[tuple[str, str]] = [
    ("cama_mesa_banho", "Maison et literie"),
    ("beleza_saude", "Beauté et santé"),
    ("esporte_lazer", "Sport et loisirs"),
    ("informatica_acessorios", "Informatique et accessoires"),
    ("moveis_decoracao", "Mobilier et décoration"),
    ("utilidades_domesticas", "Équipement ménager"),
    ("relogios_presentes", "Montres et cadeaux"),
    ("telefonia", "Téléphonie"),
    ("automotivo", "Automobile"),
    ("brinquedos", "Jouets et jeux"),
    ("ferramentas_jardim", "Jardin et outillage"),
    ("perfumaria", "Parfumerie"),
    ("bebes", "Puériculture"),
    ("eletronicos", "Électronique"),
    ("papelaria", "Papeterie"),
    ("fashion_bolsas_e_acessorios", "Mode et accessoires"),
    ("pet_shop", "Animalerie"),
    ("moveis_escritorio", "Mobilier de bureau"),
    ("cool_stuff", "Articles cadeaux et loisirs"),
    ("unknown", "Autre catégorie"),
]
CATEGORY_SLUG_TO_FR: dict[str, str] = dict(CATEGORY_OPTIONS)
CATEGORY_SLUGS: list[str] = [slug for slug, _ in CATEGORY_OPTIONS]

DOCUMENT_TITLES: dict[str, str] = {
    "procedure_retard_livraison.md": "Procédure — Gestion des retards de livraison",
    "procedure_relance_vendeur.md": "Procédure — Relance des vendeurs",
    "procedure_escalade_transporteur.md": "Procédure — Escalade transporteur",
    "guide_communication_client.md": "Guide — Communication proactive client",
    "manuel_operations_marketplace.md": "Manuel des opérations logistiques",
    "regles_seuil_et_priorisation.md": "Règles de priorisation et seuils d'alerte",
    "note_transporteur_pic_saisonnier.md": "Note opérationnelle — Pics saisonniers",
    "contrat_tarifs_transporteurs_2026.md": "Contrat tarifaire transporteurs 2026 (Direction)",
}

RISK_LABELS: dict[str, str] = {
    "eleve": "Élevé",
    "modere": "Modéré",
    "faible": "Faible",
}

CLAIM_CATEGORY_LABELS: dict[str, str] = {
    "retard_transporteur": "Retard transporteur",
    "colis_bloque": "Colis bloqué en transit",
    "vendeur_non_expedie": "Retard d'expédition vendeur",
    "adresse_erronee": "Adresse incorrecte",
    "colis_endommage": "Colis endommagé",
    "autre": "Autre incident",
}

URGENCY_LABELS: dict[int, tuple[str, str]] = {
    3: ("Haute (traitement immédiat)", "pill-high"),
    2: ("Moyenne (sous 24 h)", "pill-mid"),
    1: ("Normale (suivi standard)", "pill-low"),
}

# --- Lecture automatique du fichier .env côté serveur (sans jamais exposer la clé dans l'UI) ---
PROJECT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def _read_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        values[key.strip()] = val
    return values


def _server_env_defaults() -> tuple[str, str]:
    file_env = _read_env_file(PROJECT_ENV_PATH)
    url = os.getenv("OLIST_API_URL") or file_env.get("OLIST_API_URL") or "http://localhost:8000"
    key = os.getenv("OLIST_API_KEY") or file_env.get("OLIST_API_KEY") or ""
    return url.strip(), key.strip()


def format_state(code: str) -> str:
    name = STATE_NAMES.get(code)
    return f"{code} — {name}" if name else code


def format_category(slug: str) -> str:
    return CATEGORY_SLUG_TO_FR.get(slug, slug.replace("_", " ").capitalize())


def format_doc_title(filename: str) -> str:
    return DOCUMENT_TITLES.get(filename, filename.replace(".md", "").replace("_", " ").capitalize())


def format_factor_label(raw_label: str) -> str:
    """Convertit tout libellé de facteur (y compris encodage par catégorie/État) en français naturel."""
    if raw_label.startswith("customer_state_"):
        code = raw_label.replace("customer_state_", "")
        return f"Destination : {STATE_NAMES.get(code, code)} ({code})"
    if raw_label.startswith("seller_state_"):
        code = raw_label.replace("seller_state_", "")
        return f"Origine : {STATE_NAMES.get(code, code)} ({code})"
    if raw_label.startswith("product_category_name_"):
        slug = raw_label.replace("product_category_name_", "")
        return f"Catégorie : {format_category(slug)}"
    replacements = {
        "Délai promis par Olist (j)": "Délai annoncé au client (j)",
        "Tension récente marketplace (14 j)": "Tension logistique récente (14 j)",
        "Marge promise vs délai réel route (j)": "Écart entre délai annoncé et délai habituel",
        "Marge promise / 1 000 km": "Marge de délai par 1 000 km",
        "Ratio frais / prix": "Part des frais de livraison",
        "Charge vendeur (7 derniers jours)": "Activité du vendeur (7 jours)",
        "Charge vendeur (30 derniers jours)": "Activité du vendeur (30 jours)",
    }
    return replacements.get(raw_label, raw_label)


def format_timestamp_fr(iso_str: str) -> str:
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%d/%m/%Y %H:%M")
    except ValueError:
        return iso_str


# --- Identité visuelle moderne en thème clair (sobre, épurée, sans émojis) ---
MODERN_LIGHT_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #0F172A;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
[data-testid="stDeployButton"],
[data-testid="stAppDeployButton"],
[data-testid="stToolbarActions"] {display: none !important;}
[data-testid="stHeaderActionElements"] {display: none !important;}
header[data-testid="stHeader"] {
    background: rgba(247, 248, 250, 0.88);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid #E2E8F0;
}

.stApp {
    background-color: #F7F8FA;
}

.block-container {
    padding-top: 3.6rem !important;
    padding-bottom: 3.2rem;
    max-width: 1260px;
}

/* Barre latérale structurée et alignée à gauche */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.35rem;
    padding-left: 1rem;
    padding-right: 1rem;
}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.4rem !important;
}
section[data-testid="stSidebar"] [data-testid="stMarkdown"],
section[data-testid="stSidebar"] [data-testid="stMarkdown"] > div,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] [data-testid="stElementContainer"] {
    margin-bottom: 0 !important;
    margin-top: 0 !important;
}

.brand-wrap {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 2px 4px 16px 4px;
    border-bottom: 1px solid #F1F5F9;
    margin-bottom: 6px;
}
.brand-mark {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    background: linear-gradient(145deg, #0F2D4A 0%, #164E63 100%);
    color: #FFFFFF;
    font-family: 'Plus Jakarta Sans', 'IBM Plex Sans', sans-serif;
    font-size: 0.82rem;
    font-weight: 700;
    letter-spacing: 0.04em;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 2px 6px rgba(15, 45, 74, 0.18);
}
.brand-title {
    font-family: 'Plus Jakarta Sans', 'IBM Plex Sans', sans-serif;
    font-size: 1.02rem;
    font-weight: 700;
    color: #0F2D4A;
    letter-spacing: -0.02em;
    line-height: 1.2;
}
.brand-sub {
    font-size: 0.75rem;
    color: #64748B;
    margin-top: 2px;
}

.nav-section {
    display: block;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #94A3B8;
    padding: 12px 8px 6px 8px;
    margin: 0;
    line-height: 1.4;
    text-align: left;
}
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.nav-section) {
    margin-bottom: 4px !important;
    min-height: 30px !important;
}

/* Boutons de navigation latérale strictement alignés à gauche */
section[data-testid="stSidebar"] button[data-testid^="stBaseButton"],
section[data-testid="stSidebar"] .stButton > button {
    display: flex !important;
    justify-content: flex-start !important;
    align-items: center !important;
    text-align: left !important;
    width: 100% !important;
    padding: 0.56rem 0.85rem !important;
    border-radius: 8px !important;
    border: 1px solid transparent !important;
    background: transparent !important;
    color: #475569 !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    box-shadow: none !important;
    transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease !important;
}
section[data-testid="stSidebar"] button[data-testid^="stBaseButton"] > div,
section[data-testid="stSidebar"] button[data-testid^="stBaseButton"] div[data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] button[data-testid^="stBaseButton"] p,
section[data-testid="stSidebar"] .stButton > button p {
    width: 100% !important;
    text-align: left !important;
    justify-content: flex-start !important;
    margin: 0 !important;
}
section[data-testid="stSidebar"] button[data-testid^="stBaseButton"]:hover,
section[data-testid="stSidebar"] .stButton > button:hover {
    background: #F1F5F9 !important;
    color: #0F2D4A !important;
    border-color: transparent !important;
}
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"],
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: #EEF5FB !important;
    color: #0F2D4A !important;
    font-weight: 600 !important;
    border: 1px solid #D3E3F3 !important;
    box-shadow: inset 3px 0 0 #0F2D4A !important;
}
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover,
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    background: #E5EFF9 !important;
    color: #0F2D4A !important;
}

/* Carte d'état en bas de la barre latérale */
.sidebar-status-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 12px 14px;
    margin-top: 14px;
    text-align: left;
}
.status-line {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 0.8rem;
    color: #334155;
    line-height: 1.5;
}
.status-left {
    display: flex;
    align-items: center;
    gap: 8px;
}
.status-sep {
    height: 1px;
    background: #E2E8F0;
    margin: 9px 0;
}
.role-chip {
    font-size: 0.72rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    background: #EEF5FB;
    color: #0F2D4A;
    border: 1px solid #D3E3F3;
}
.dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}
.dot-ok { background-color: #059669; box-shadow: 0 0 0 3px rgba(5, 150, 105, 0.14); }
.dot-navy { background-color: #0F2D4A; }
.dot-warn { background-color: #D97706; }
.dot-err { background-color: #DC2626; box-shadow: 0 0 0 3px rgba(220, 38, 38, 0.14); }
.dot-muted { background-color: #94A3B8; }

/* En-tête de page éditorial moderne */
.page-head {
    padding-bottom: 18px;
    border-bottom: 1px solid #E2E8F0;
    margin-bottom: 24px;
}
.page-eyebrow {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #0E7490;
    margin-bottom: 5px;
}
.page-title {
    font-family: 'Plus Jakarta Sans', 'IBM Plex Sans', sans-serif;
    font-size: 1.62rem;
    font-weight: 700;
    color: #0F2D4A;
    letter-spacing: -0.025em;
    margin: 0 0 5px 0;
    line-height: 1.2;
}
.page-sub {
    font-size: 0.91rem;
    color: #475569;
    margin: 0;
}

/* Cartes d'indicateurs KPI modernes */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #0F2D4A;
    border-radius: 12px;
    padding: 18px 20px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    transition: box-shadow 0.18s ease, border-color 0.18s ease;
    min-height: 126px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}
.kpi-card:hover {
    border-color: #CBD5E1;
    border-top-color: #0E7490;
    box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
}
.kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.055em;
    color: #64748B;
    white-space: nowrap;
}
.kpi-value {
    font-family: 'Plus Jakarta Sans', 'IBM Plex Sans', sans-serif;
    font-size: 1.56rem;
    font-weight: 700;
    color: #0F172A;
    font-variant-numeric: tabular-nums;
    margin: 6px 0 4px 0;
    letter-spacing: -0.025em;
    line-height: 1.15;
    white-space: nowrap;
}
.kpi-note {
    font-size: 0.79rem;
    color: #64748B;
    line-height: 1.35;
}
.tone-ok { color: #047857; font-weight: 500; }
.tone-warn { color: #B45309; font-weight: 500; }
.tone-alert { color: #B91C1C; font-weight: 500; }

/* Panneaux de contenu */
.panel {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 22px 24px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    margin-bottom: 16px;
}

.section-title {
    font-family: 'Plus Jakarta Sans', 'IBM Plex Sans', sans-serif;
    font-size: 1.02rem;
    font-weight: 600;
    color: #0F2D4A;
    margin: 8px 0 12px 0;
    letter-spacing: -0.015em;
}

/* Badges / pastilles */
.pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    border: 1px solid #E2E8F0;
    background: #F1F5F9;
    color: #334155;
    margin-right: 6px;
}
.pill-low { background: #ECFDF5; border-color: #A7F3D0; color: #047857; }
.pill-mid { background: #FFFBEB; border-color: #FDE68A; color: #B45309; }
.pill-high { background: #FEF2F2; border-color: #FECACA; color: #B91C1C; }
.pill-navy { background: #EEF5FB; border-color: #CBDCEB; color: #0F2D4A; }

/* Bandeau d'action métier */
.action-banner {
    padding: 15px 18px;
    border-radius: 10px;
    border: 1px solid #E2E8F0;
    border-left: 4px solid #0F2D4A;
    background: #FFFFFF;
    font-size: 0.88rem;
    color: #1E293B;
    margin-top: 12px;
    line-height: 1.55;
}
.banner-high { border-left-color: #B91C1C; background: #FEF2F2; border-color: #FECACA; }
.banner-mid { border-left-color: #B45309; background: #FFFBEB; border-color: #FDE68A; }
.banner-low { border-left-color: #047857; background: #ECFDF5; border-color: #A7F3D0; }

/* Boutons zone principale */
.main .stButton > button,
section.main button[data-testid^="stBaseButton"] {
    border-radius: 8px;
    font-weight: 500;
    font-size: 0.87rem;
    border: 1px solid #CBD5E1;
    background-color: #FFFFFF;
    color: #1E293B;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    transition: all 0.15s ease;
}
.main .stButton > button:hover,
section.main button[data-testid^="stBaseButton"]:hover {
    background-color: #F8FAFC;
    border-color: #0F2D4A;
    color: #0F2D4A;
}
.main .stButton > button[kind="primary"],
section.main button[data-testid="stBaseButton-primary"],
div[data-testid="stFormSubmitButton"] > button {
    background-color: #0F2D4A;
    border-color: #0F2D4A;
    color: #FFFFFF;
    border-radius: 8px;
    font-weight: 600;
}
.main .stButton > button[kind="primary"]:hover,
section.main button[data-testid="stBaseButton-primary"]:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background-color: #092036;
    border-color: #092036;
    color: #FFFFFF;
}

/* Sources documentaires */
.doc-chip {
    display: inline-block;
    margin-top: 6px;
    margin-right: 6px;
    padding: 4px 10px;
    font-size: 0.76rem;
    font-weight: 500;
    color: #0F2D4A;
    background: #EEF5FB;
    border: 1px solid #D3E3F3;
    border-radius: 6px;
}

/* Formulaires */
div[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 22px 24px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}

/* Onglets modernes */
button[data-baseweb="tab"] {
    font-size: 0.9rem;
    font-weight: 500;
    color: #64748B;
    padding-bottom: 10px;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #0F2D4A;
    font-weight: 600;
}

/* Tableaux */
div[data-testid="stDataFrame"] {
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    overflow: hidden;
    background: #FFFFFF;
}
</style>
"""
st.markdown(MODERN_LIGHT_CSS, unsafe_allow_html=True)

# --- Initialisation de session (clé chargée automatiquement depuis .env) ---
default_url, default_key = _server_env_defaults()

if "page" not in st.session_state:
    st.session_state["page"] = "Tableau de bord"
if "api_url" not in st.session_state:
    st.session_state["api_url"] = default_url
if "api_key" not in st.session_state:
    st.session_state["api_key"] = default_key
if "key_source" not in st.session_state:
    st.session_state["key_source"] = "env" if default_key else "none"
if "auth_role" not in st.session_state:
    st.session_state["auth_role"] = None
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "sim_preset" not in st.session_state:
    st.session_state["sim_preset"] = {
        "seller_state": "SP",
        "customer_state": "BA",
        "category": "cama_mesa_banho",
        "same_city": False,
        "price": 149.9,
        "freight": 28.5,
        "weight": 1200.0,
        "volume": 4500.0,
        "estimated_days": 14.0,
        "shipping_limit": 5.0,
        "seller_orders_7d": 6.0,
        "seller_late_pct": 8,
    }


@st.cache_data
def load_processed(path: str) -> pd.DataFrame | None:
    p = Path(path)
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data
def load_json_file(path: str) -> dict | None:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def get_client() -> OlistClient:
    return OlistClient(st.session_state["api_url"], api_key=st.session_state["api_key"] or None)


def check_connection() -> tuple[dict | None, str | None]:
    try:
        health = get_client().health()
    except Exception:
        return None, None
    role = None
    if st.session_state["api_key"]:
        try:
            role = get_client().whoami().get("role")
        except Exception:
            role = "invalide"
    return health, role


def render_html(markup: str) -> None:
    """Rend un bloc HTML compacté sur une ligne (évite tout bloc de code Markdown dans Streamlit)."""
    compact = " ".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def render_header(title: str, subtitle: str, eyebrow: str = "") -> None:
    eyebrow_html = f'<div class="page-eyebrow">{eyebrow}</div>' if eyebrow else ""
    render_html(
        f"""
        <div class="page-head">
            {eyebrow_html}
            <h1 class="page-title">{title}</h1>
            <p class="page-sub">{subtitle}</p>
        </div>
        """
    )


def render_kpi(label: str, value: str, note: str, tone: str = "") -> None:
    render_html(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note {tone}">{note}</div>
        </div>
        """
    )


def render_risk_panel(prob: float, threshold: float, risk_level: str) -> str:
    pct = max(0.0, min(1.0, prob))
    if risk_level == "eleve":
        bar_col, pill_cls, label = "#B91C1C", "pill-high", "Risque élevé"
    elif risk_level == "modere":
        bar_col, pill_cls, label = "#D97706", "pill-mid", "Risque modéré"
    else:
        bar_col, pill_cls, label = "#059669", "pill-low", "Risque faible"

    width_pct = round(pct * 100, 1)
    thr_pct = round(threshold * 100, 1)
    raw = f"""
    <div class="panel" style="margin-bottom:0;">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
            <span class="kpi-label">Probabilité de retard</span>
            <span class="pill {pill_cls}">{label}</span>
        </div>
        <div style="font-family:'Plus Jakarta Sans',sans-serif; font-size:2.35rem; font-weight:700;
                    color:#111827; font-variant-numeric:tabular-nums; line-height:1.05; margin-bottom:16px;">
            {width_pct:.1f} %
        </div>
        <div style="position:relative; height:10px; background:#E5E7EB; border-radius:999px;">
            <div style="width:{width_pct}%; height:100%; background:{bar_col}; border-radius:999px;"></div>
            <div style="position:absolute; left:{thr_pct}%; top:-4px; width:2px; height:18px;
                        background:#0F2D4A; border-radius:2px;"></div>
        </div>
        <div style="display:flex; justify-content:space-between; font-size:0.75rem; color:#6B7280;
                    margin-top:9px; font-variant-numeric:tabular-nums;">
            <span>0 %</span>
            <span>Seuil d'alerte : {thr_pct:.0f} %</span>
            <span>100 %</span>
        </div>
    </div>
    """
    return " ".join(line.strip() for line in raw.splitlines() if line.strip())


def ensure_access_ready() -> bool:
    if health_info is None:
        render_html(
            """
            <div class="action-banner banner-high">
                <strong>Service indisponible.</strong> Vérifiez que le service est démarré
                dans la section <strong>Paramètres</strong>.
            </div>
            """
        )
        return False
    if st.session_state["api_key"] and detected_role in ("operateur", "admin"):
        return True
    render_html(
        """
        <div class="action-banner banner-mid">
            <strong>Accès non configuré.</strong> Vérifiez votre profil d'accès dans
            <strong>Paramètres</strong>.
        </div>
        """
    )
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    if st.button("Ouvrir les paramètres", type="primary"):
        st.session_state["page"] = "Paramètres"
        st.rerun()
    return False


# --- Barre latérale sobre et orientée client ---
s = get_settings()
health_info, detected_role = check_connection()
st.session_state["auth_role"] = detected_role

NAV_GROUPS: list[tuple[str, list[str]]] = [
    ("Pilotage", ["Tableau de bord", "Évaluer une commande", "Alertes du jour"]),
    ("Opérations", ["Assistant procédures", "Paramètres"]),
]

with st.sidebar:
    render_html(
        """
        <div class="brand-wrap">
            <div class="brand-mark">OL</div>
            <div>
                <div class="brand-title">Olist Logistique</div>
                <div class="brand-sub">Suivi des livraisons</div>
            </div>
        </div>
        """
    )

    for group_title, group_pages in NAV_GROUPS:
        render_html(f'<div class="nav-section">{group_title}</div>')
        for page_name in group_pages:
            is_active = st.session_state["page"] == page_name
            if st.button(
                page_name,
                key=f"nav_{page_name}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state["page"] = page_name
                st.rerun()

    svc_dot = "dot-ok" if health_info else "dot-err"
    svc_txt = "Service en ligne" if health_info else "Service indisponible"
    role_badge = {
        "admin": "Administrateur",
        "operateur": "Opérateur",
        "invalide": "Clé invalide",
    }.get(detected_role or "", "Non connecté")

    render_html(
        f"""
        <div class="sidebar-status-card">
            <div class="status-line">
                <span class="status-left"><span class="dot {svc_dot}"></span>{svc_txt}</span>
            </div>
            <div class="status-sep"></div>
            <div class="status-line">
                <span style="color:#64748B;">Profil</span>
                <span class="role-chip">{role_badge}</span>
            </div>
        </div>
        """
    )


# ==============================================================================
# PAGE 1 : TABLEAU DE BORD
# ==============================================================================
if st.session_state["page"] == "Tableau de bord":
    render_header(
        "Tableau de bord",
        "Indicateurs clés de livraison, évolution mensuelle et disparités régionales.",
        eyebrow="Pilotage · Vue globale",
    )

    df = load_processed(str(s.processed_path))
    metrics = load_json_file(str(s.metrics_path))

    if df is None:
        st.warning("Les données de suivi ne sont pas encore disponibles.")
    else:
        ct = (metrics or {}).get("classification_test", {})
        rt = (metrics or {}).get("regression_test", {})
        bt = (metrics or {}).get("baselines_test", {})

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi(
                "Commandes suivies",
                f"{len(df):,}".replace(",", " "),
                f"Retards constatés : {df['is_late'].mean() * 100:.1f} %",
            )
        with k2:
            render_kpi(
                "Retards anticipés",
                f"{ct.get('recall', 0) * 100:.1f} %",
                f"Fiabilité des alertes : {ct.get('precision', 0) * 100:.1f} %",
                "tone-ok",
            )
        with k3:
            olist_mae = bt.get("olist_estimated_date_mae_days", 13.1)
            cur_mae = rt.get("mae_days", 3.98)
            render_kpi(
                "Écart moyen délai",
                f"{cur_mae:.2f} jours",
                f"Contre {olist_mae:.1f} j (date initiale)",
                "tone-ok",
            )
        with k4:
            render_kpi(
                "Délai médian réel",
                f"{df['delivery_days'].median():.1f} jours",
                f"Distance médiane : {df['distance_km'].median():.0f} km",
            )

        st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
        col_map, col_trend = st.columns([1.08, 1.0])

        with col_map:
            st.markdown(
                '<div class="section-title">Retards par État de destination</div>',
                unsafe_allow_html=True,
            )
            st_agg = df.groupby("customer_state", as_index=False).agg(
                orders=("is_late", "count"),
                late_rate=("is_late", "mean"),
            )
            st_agg["state_label"] = st_agg["customer_state"].map(
                lambda c: f"{STATE_NAMES.get(c, c)} ({c})"
            )
            st_agg["lat"] = st_agg["customer_state"].map(lambda x: STATE_CENTROIDS.get(x, (-15.0, -47.0))[0])
            st_agg["lon"] = st_agg["customer_state"].map(lambda x: STATE_CENTROIDS.get(x, (-15.0, -47.0))[1])
            st_agg["late_pct"] = (st_agg["late_rate"] * 100).round(1)
            st_agg["radius"] = (st_agg["orders"] ** 0.44) * 4200
            st_agg["r_col"] = (st_agg["late_rate"] * 1850).clip(20, 190).astype(int)
            st_agg["g_col"] = (150 - st_agg["late_rate"] * 860).clip(45, 130).astype(int)
            st_agg["b_col"] = (175 - st_agg["late_rate"] * 950).clip(48, 148).astype(int)

            corridors = (
                df[df["same_state"] == 0]
                .groupby(["seller_state", "customer_state"], as_index=False)
                .agg(orders=("is_late", "count"))
                .sort_values("orders", ascending=False)
                .head(10)
            )
            corridors["s_lat"] = corridors["seller_state"].map(lambda x: STATE_CENTROIDS.get(x, (-23.5, -46.6))[0])
            corridors["s_lon"] = corridors["seller_state"].map(lambda x: STATE_CENTROIDS.get(x, (-23.5, -46.6))[1])
            corridors["c_lat"] = corridors["customer_state"].map(
                lambda x: STATE_CENTROIDS.get(x, (-15.0, -47.0))[0]
            )
            corridors["c_lon"] = corridors["customer_state"].map(
                lambda x: STATE_CENTROIDS.get(x, (-15.0, -47.0))[1]
            )

            scatter = pdk.Layer(
                "ScatterplotLayer",
                data=st_agg,
                get_position="[lon, lat]",
                get_radius="radius",
                get_fill_color="[r_col, g_col, b_col, 175]",
                pickable=True,
            )
            arcs = pdk.Layer(
                "ArcLayer",
                data=corridors,
                get_source_position="[s_lon, s_lat]",
                get_target_position="[c_lon, c_lat]",
                get_source_color=[15, 45, 74, 110],
                get_target_color=[14, 116, 144, 145],
                get_width=2,
                pickable=False,
            )
            st.pydeck_chart(
                pdk.Deck(
                    map_style="light",
                    layers=[arcs, scatter],
                    initial_view_state=pdk.ViewState(latitude=-15.5, longitude=-50.0, zoom=3.1, pitch=28),
                    tooltip={
                        "html": "<b>{state_label}</b><br/>Commandes : {orders}<br/>"
                        "Taux de retard : {late_pct} %",
                        "style": {
                            "backgroundColor": "#FFFFFF",
                            "color": "#111827",
                            "border": "1px solid #E5E7EB",
                            "borderRadius": "6px",
                        },
                    },
                ),
                use_container_width=True,
            )

        with col_trend:
            st.markdown(
                '<div class="section-title">Évolution mensuelle du taux de retard</div>',
                unsafe_allow_html=True,
            )
            monthly = (
                df.assign(mois=df["order_purchase_timestamp"].dt.to_period("M").astype(str))
                .groupby("mois", as_index=False)["is_late"]
                .mean()
            )
            monthly["taux_pct"] = (monthly["is_late"] * 100).round(2)

            area = (
                alt.Chart(monthly)
                .mark_area(
                    line={"color": "#0F2D4A", "strokeWidth": 2.2},
                    color=alt.Gradient(
                        gradient="linear",
                        stops=[
                            alt.GradientStop(color="rgba(15, 45, 74, 0.22)", offset=0),
                            alt.GradientStop(color="rgba(15, 45, 74, 0.02)", offset=1),
                        ],
                        x1=1,
                        x2=1,
                        y1=0,
                        y2=1,
                    ),
                )
                .encode(
                    x=alt.X("mois:N", title="Mois", axis=alt.Axis(labelAngle=-45, labelColor="#4B5563")),
                    y=alt.Y("taux_pct:Q", title="Taux de retard (%)", axis=alt.Axis(labelColor="#4B5563")),
                    tooltip=[
                        alt.Tooltip("mois:N", title="Mois"),
                        alt.Tooltip("taux_pct:Q", title="Retards (%)", format=".1f"),
                    ],
                )
                .properties(height=360)
            )
            crisis_line = (
                alt.Chart(pd.DataFrame({"y": [12.0]}))
                .mark_rule(color="#B91C1C", strokeDash=[5, 4], strokeWidth=1.4)
                .encode(y="y:Q")
            )
            st.altair_chart(
                (area + crisis_line).configure_view(strokeWidth=0).configure_axis(gridColor="#E5E7EB"),
                use_container_width=True,
            )
            st.caption("La ligne pointillée indique le seuil de vigilance logistique (12 %).")

        if metrics and metrics.get("regional_fairness_test"):
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            st.markdown('<div class="section-title">Performance par région</div>', unsafe_allow_html=True)
            fair_df = (
                pd.DataFrame(metrics["regional_fairness_test"])
                .T.reset_index()
                .rename(
                    columns={
                        "index": "Région",
                        "n_orders": "Commandes",
                        "late_rate": "Taux de retard",
                        "recall": "Retards anticipés",
                        "precision": "Fiabilité",
                        "mae_days": "Écart moyen (j)",
                    }
                )
            )
            c_chart, c_tbl = st.columns([1.0, 1.15])
            with c_chart:
                melted = fair_df.melt(
                    id_vars="Région",
                    value_vars=["Retards anticipés", "Fiabilité", "Taux de retard"],
                    var_name="Indicateur",
                    value_name="Valeur",
                )
                melted["Pourcentage"] = (melted["Valeur"] * 100).round(1)
                bar_eq = (
                    alt.Chart(melted)
                    .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                    .encode(
                        x=alt.X("Région:N", title="", axis=alt.Axis(labelColor="#374151")),
                        xOffset="Indicateur:N",
                        y=alt.Y("Pourcentage:Q", title="%", axis=alt.Axis(labelColor="#4B5563")),
                        color=alt.Color(
                            "Indicateur:N",
                            legend=alt.Legend(orient="top", title=None),
                            scale=alt.Scale(
                                domain=["Retards anticipés", "Fiabilité", "Taux de retard"],
                                range=["#0F2D4A", "#0E7490", "#D97706"],
                            ),
                        ),
                        tooltip=[
                            alt.Tooltip("Région:N", title="Région"),
                            alt.Tooltip("Indicateur:N", title="Indicateur"),
                            alt.Tooltip("Pourcentage:Q", title="Valeur (%)", format=".1f"),
                        ],
                    )
                    .properties(height=275)
                    .configure_view(strokeWidth=0)
                    .configure_axis(gridColor="#E5E7EB")
                )
                st.altair_chart(bar_eq, use_container_width=True)
            with c_tbl:
                tbl_df = fair_df[
                    ["Région", "Commandes", "Taux de retard", "Retards anticipés", "Fiabilité", "Écart moyen (j)"]
                ].copy()
                tbl_df["Taux de retard"] = tbl_df["Taux de retard"] * 100
                st.dataframe(
                    tbl_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Taux de retard": st.column_config.NumberColumn("Taux de retard", format="%.1f %%"),
                        "Retards anticipés": st.column_config.ProgressColumn(
                            "Retards anticipés", min_value=0.0, max_value=1.0, format="%.0f %%"
                        ),
                        "Fiabilité": st.column_config.ProgressColumn(
                            "Fiabilité", min_value=0.0, max_value=1.0, format="%.0f %%"
                        ),
                        "Écart moyen (j)": st.column_config.NumberColumn("Écart moyen (j)", format="%.2f"),
                    },
                )


# ==============================================================================
# PAGE 2 : ÉVALUER UNE COMMANDE
# ==============================================================================
elif st.session_state["page"] == "Évaluer une commande":
    render_header(
        "Évaluer une commande",
        "Estimez le risque de retard et le délai probable avant l'expédition.",
        eyebrow="Pilotage · Simulation",
    )

    if ensure_access_ready():
        st.caption("Scénarios rapides")
        p1, p2, p3 = st.columns(3)
        if p1.button("Livraison locale (SP → SP)", use_container_width=True):
            st.session_state["sim_preset"] = {
                "seller_state": "SP",
                "customer_state": "SP",
                "category": "beleza_saude",
                "same_city": True,
                "price": 89.0,
                "freight": 12.0,
                "weight": 450.0,
                "volume": 1800.0,
                "estimated_days": 12.0,
                "shipping_limit": 4.0,
                "seller_orders_7d": 2.0,
                "seller_late_pct": 3,
            }
            st.rerun()
        if p2.button("Trajet inter-États (SP → BA)", use_container_width=True):
            st.session_state["sim_preset"] = {
                "seller_state": "SP",
                "customer_state": "BA",
                "category": "cama_mesa_banho",
                "same_city": False,
                "price": 149.9,
                "freight": 28.5,
                "weight": 1200.0,
                "volume": 4500.0,
                "estimated_days": 14.0,
                "shipping_limit": 5.0,
                "seller_orders_7d": 6.0,
                "seller_late_pct": 8,
            }
            st.rerun()
        if p3.button("Pic d'activité (SP → CE)", use_container_width=True):
            st.session_state["sim_preset"] = {
                "seller_state": "SP",
                "customer_state": "CE",
                "category": "moveis_decoracao",
                "same_city": False,
                "price": 320.0,
                "freight": 54.0,
                "weight": 6500.0,
                "volume": 35000.0,
                "estimated_days": 15.0,
                "shipping_limit": 3.0,
                "seller_orders_7d": 42.0,
                "seller_late_pct": 22,
            }
            st.rerun()

        preset = st.session_state["sim_preset"]
        cat_default = preset["category"] if preset["category"] in CATEGORY_SLUGS else "unknown"

        with st.form("order_eval_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Trajet et article**")
                seller_state = st.selectbox(
                    "Origine (vendeur)",
                    BRAZIL_STATES,
                    index=BRAZIL_STATES.index(preset["seller_state"]),
                    format_func=format_state,
                )
                customer_state = st.selectbox(
                    "Destination (client)",
                    BRAZIL_STATES,
                    index=BRAZIL_STATES.index(preset["customer_state"]),
                    format_func=format_state,
                )
                category = st.selectbox(
                    "Catégorie d'article",
                    CATEGORY_SLUGS,
                    index=CATEGORY_SLUGS.index(cat_default),
                    format_func=format_category,
                )
                same_city = st.checkbox(
                    "Expédition et livraison dans la même ville",
                    value=preset["same_city"],
                )
            with c2:
                st.markdown("**Colis et tarif**")
                price = st.number_input("Montant des articles (R$)", 1.0, 50000.0, float(preset["price"]))
                freight = st.number_input("Frais de livraison (R$)", 0.0, 5000.0, float(preset["freight"]))
                weight = st.number_input("Poids du colis (g)", 1.0, 100000.0, float(preset["weight"]))
                volume = st.number_input("Volume du colis (cm³)", 1.0, 1000000.0, float(preset["volume"]))
            with c3:
                st.markdown("**Délais et vendeur**")
                estimated_days = st.slider(
                    "Délai annoncé au client (jours)", 1.0, 90.0, float(preset["estimated_days"])
                )
                shipping_limit = st.slider(
                    "Délai d'expédition vendeur (jours)", 1.0, 30.0, float(preset["shipping_limit"])
                )
                seller_orders_7d = st.number_input(
                    "Commandes du vendeur (7 jours)", 0.0, 1000.0, float(preset["seller_orders_7d"])
                )
                seller_late_pct = st.slider(
                    "Historique de retards du vendeur (%)", 0, 100, int(preset["seller_late_pct"])
                )

            run_pred = st.form_submit_button("Calculer l'estimation", type="primary")

        if run_pred:
            payload = {
                "price": price,
                "freight_value": freight,
                "product_weight_g": weight,
                "product_volume_cm3": volume,
                "estimated_days": estimated_days,
                "shipping_limit_days": shipping_limit,
                "seller_state": seller_state,
                "customer_state": customer_state,
                "product_category_name": category,
                "same_city": same_city,
                "seller_orders_7d": seller_orders_7d,
                "seller_past_late_rate": seller_late_pct / 100.0,
            }
            try:
                res = get_client().predict(payload)
            except APIError as e:
                st.error(f"Impossible de calculer l'estimation ({e.status_code}) : {e.detail}")
            except httpx.HTTPError:
                st.error("Le service est temporairement indisponible.")
            else:
                st.session_state["last_prediction"] = (payload, res)

        if "last_prediction" in st.session_state:
            st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
            payload, res = st.session_state["last_prediction"]
            left_col, right_col = st.columns([0.95, 1.35])
            with left_col:
                st.markdown(
                    render_risk_panel(res["late_probability"], res["threshold"], res["risk_level"]),
                    unsafe_allow_html=True,
                )
            with right_col:
                gap = res["predicted_delivery_days"] - payload["estimated_days"]
                m1, m2, m3 = st.columns(3)
                with m1:
                    render_kpi("Délai annoncé", f"{payload['estimated_days']:.0f} j", "Affiché au client")
                with m2:
                    render_kpi(
                        "Délai estimé",
                        f"{res['predicted_delivery_days']:.1f} j",
                        f"{'+' if gap >= 0 else ''}{gap:.1f} j vs délai annoncé",
                        "tone-alert" if gap > 1.5 else ("tone-warn" if gap > 0 else "tone-ok"),
                    )
                with m3:
                    dist_fmt = f"{res['distance_km']:,.0f}".replace(",", " ")
                    render_kpi(
                        "Distance",
                        f"{dist_fmt} km",
                        f"{payload['seller_state']} → {payload['customer_state']}",
                    )

                if res["risk_level"] == "eleve":
                    st.markdown(
                        '<div class="action-banner banner-high">'
                        "<strong>Action prioritaire (sous 2 h) :</strong> relancer le vendeur ou le "
                        "transporteur, ou proposer un ajustement de la date annoncée (max. +5 jours ouvrés)."
                        "</div>",
                        unsafe_allow_html=True,
                    )
                elif res["risk_level"] == "modere":
                    st.markdown(
                        '<div class="action-banner banner-mid">'
                        "<strong>Suivi préventif (sous 24 h) :</strong> vérifier le respect de la date "
                        "limite d'expédition et programmer un rappel vendeur."
                        "</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<div class="action-banner banner-low">'
                        "<strong>Suivi normal :</strong> aucune intervention prioritaire requise à ce stade."
                        "</div>",
                        unsafe_allow_html=True,
                    )

            if res.get("shap_factors"):
                st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
                st.markdown('<div class="section-title">Facteurs déterminants</div>', unsafe_allow_html=True)
                shap_df = pd.DataFrame(res["shap_factors"])
                shap_df["Facteur"] = shap_df["label"].map(format_factor_label)
                shap_df["Effet"] = shap_df["impact"].map(
                    lambda x: "Augmente le risque" if x >= 0 else "Réduit le risque"
                )
                bar = (
                    alt.Chart(shap_df)
                    .mark_bar(cornerRadiusEnd=4)
                    .encode(
                        y=alt.Y(
                            "Facteur:N",
                            sort=alt.EncodingSortField(field="impact", order="descending"),
                            title="",
                            axis=alt.Axis(labelColor="#1F2937", labelLimit=340, labelOverlap=False),
                        ),
                        x=alt.X("impact:Q", title="Contribution au risque"),
                        color=alt.Color(
                            "Effet:N",
                            legend=alt.Legend(orient="top", title=None),
                            scale=alt.Scale(
                                domain=["Augmente le risque", "Réduit le risque"],
                                range=["#B91C1C", "#059669"],
                            ),
                        ),
                        tooltip=[
                            alt.Tooltip("Facteur:N", title="Facteur"),
                            alt.Tooltip("impact:Q", title="Influence", format="+.3f"),
                        ],
                    )
                    .properties(height=280)
                    .configure_view(strokeWidth=0)
                    .configure_axis(gridColor="#E5E7EB")
                )
                st.altair_chart(bar, use_container_width=True)


# ==============================================================================
# PAGE 3 : ALERTES DU JOUR
# ==============================================================================
elif st.session_state["page"] == "Alertes du jour":
    render_header(
        "Alertes du jour",
        "Priorisation des commandes pour la revue matinale de 9 h et suivi d'activité.",
        eyebrow="Pilotage · Revue quotidienne",
    )

    if ensure_access_ready():
        c_left, c_mid, c_right = st.columns([1.2, 1.1, 0.7])
        with c_left:
            only_alerts = st.checkbox("Commandes à risque uniquement", value=True)
        with c_mid:
            if st.button("Importer un lot de 15 commandes", use_container_width=True):
                df_full = load_processed(str(s.processed_path))
                if df_full is not None:
                    _, _, test_df = temporal_split(df_full)
                    sample = test_df.sample(n=15, random_state=42)
                    sent, flagged = 0, 0
                    with st.spinner("Évaluation des 15 commandes en cours..."):
                        for _, row in sample.iterrows():
                            res = get_client().predict({
                                "price": float(row["price"]),
                                "freight_value": float(row["freight_value"]),
                                "n_items": int(row["n_items"]),
                                "n_sellers": int(row["n_sellers"]),
                                "product_weight_g": float(row["product_weight_g"]),
                                "product_volume_cm3": float(row["product_volume_cm3"]),
                                "estimated_days": float(row["estimated_days"]),
                                "shipping_limit_days": float(row["shipping_limit_days"]),
                                "distance_km": float(row["distance_km"]),
                                "seller_state": str(row["seller_state"]),
                                "customer_state": str(row["customer_state"]),
                                "product_category_name": str(row["product_category_name"]),
                                "same_city": bool(row["same_city"] > 0.5),
                                "purchase_timestamp": row["order_purchase_timestamp"].isoformat(),
                                "seller_orders_7d": float(row["seller_orders_7d"]),
                                "seller_orders_30d": float(row["seller_orders_30d"]),
                                "market_recent_late_rate_14d": float(row["market_recent_late_rate_14d"]),
                            })
                            sent += 1
                            if res["is_late"]:
                                flagged += 1
                    st.success(f"{sent} commandes évaluées : {flagged} alertes ajoutées à la revue.")
        with c_right:
            if st.button("Actualiser", use_container_width=True):
                st.rerun()

        try:
            items = get_client().alerts(limit=100, only_alerts=only_alerts)
        except APIError as e:
            st.error(f"Impossible de charger les alertes ({e.status_code}) : {e.detail}")
            items = []
        except httpx.HTTPError:
            st.error("Le service est temporairement indisponible.")
            items = []

        high_count = sum(1 for item in items if item.get("risk_level") == "eleve")
        avg_days = (
            sum(float(item.get("predicted_delivery_days", 0.0)) for item in items) / len(items)
            if items
            else 0.0
        )

        s1, s2, s3 = st.columns(3)
        with s1:
            render_kpi("Commandes à examiner", str(len(items)), "Capacité revue 9 h : 30 / jour")
        with s2:
            render_kpi(
                "Priorité élevée",
                str(high_count),
                "Action recommandée sous 2 h",
                "tone-alert" if high_count > 0 else "tone-ok",
            )
        with s3:
            render_kpi(
                "Délai moyen estimé",
                f"{avg_days:.1f} j" if items else "—",
                "Sur les commandes affichées",
            )

        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        if not items:
            st.info("Aucune commande signalée pour le moment.")
        else:
            adf = pd.DataFrame(items)
            if "time" in adf.columns:
                adf["time"] = adf["time"].map(format_timestamp_fr)
            if "risk_level" in adf.columns:
                adf["risk_level"] = adf["risk_level"].map(lambda x: RISK_LABELS.get(str(x), str(x)))
            if "top_factor" in adf.columns:
                adf["top_factor"] = adf["top_factor"].map(lambda x: format_factor_label(str(x)))

            adf = adf.rename(
                columns={
                    "time": "Date",
                    "seller_state": "Orig.",
                    "customer_state": "Dest.",
                    "late_probability": "Risque",
                    "risk_level": "Niveau",
                    "predicted_delivery_days": "Estimé (j)",
                    "estimated_days": "Annoncé (j)",
                    "distance_km": "Dist. (km)",
                    "top_factor": "Facteur principal",
                }
            )
            cols = [
                c
                for c in (
                    "Date",
                    "Orig.",
                    "Dest.",
                    "Risque",
                    "Niveau",
                    "Estimé (j)",
                    "Annoncé (j)",
                    "Dist. (km)",
                    "Facteur principal",
                )
                if c in adf.columns
            ]
            st.dataframe(
                adf[cols],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Risque": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0),
                    "Estimé (j)": st.column_config.NumberColumn(format="%.1f"),
                    "Annoncé (j)": st.column_config.NumberColumn(format="%.0f"),
                    "Dist. (km)": st.column_config.NumberColumn(format="%.0f"),
                },
            )

        st.divider()
        st.markdown(
            '<div class="section-title">Évolution du profil des commandes récentes</div>',
            unsafe_allow_html=True,
        )
        ref_stats = load_json_file(str(s.reference_stats_path))
        pred_log = load_predictions_log(s.predictions_log)
        if ref_stats is None or len(pred_log) < 10:
            st.info(
                f"{len(pred_log)} commande(s) évaluée(s) — au moins 10 sont nécessaires pour "
                "comparer l'activité récente aux valeurs habituelles."
            )
        else:
            report = detect_drift(ref_stats, pred_log, threshold=1.0)
            var_labels = {
                "distance_km": "Distance moyenne",
                "estimated_days": "Délai annoncé moyen",
                "price": "Montant moyen",
                "freight_value": "Frais de livraison",
                "product_weight_g": "Poids moyen des colis",
                "market_recent_late_rate_14d": "Tension récente (14 j)",
            }
            if report["drifted"]:
                names = ", ".join(var_labels.get(d, d) for d in report["drifted"])
                st.warning(
                    f"Évolution notable constatée sur : {names}. "
                    "Une actualisation des estimations est recommandée."
                )
            else:
                st.success(
                    f"Activité récente conforme à l'historique ({report['n_current']} commandes récentes)."
                )
            shift_df = pd.DataFrame([
                {
                    "Indicateur": var_labels.get(k, k),
                    "Écart": v,
                    "État": "Écart important" if k in report["drifted"] else "Normal",
                }
                for k, v in report["shifts"].items()
            ])
            drift_bar = (
                alt.Chart(shift_df)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    y=alt.Y("Indicateur:N", sort="-x", title="", axis=alt.Axis(labelColor="#1F2937")),
                    x=alt.X("Écart:Q", title="Écart par rapport aux valeurs habituelles"),
                    color=alt.Color(
                        "État:N",
                        legend=alt.Legend(orient="top", title=None),
                        scale=alt.Scale(domain=["Normal", "Écart important"], range=["#0F2D4A", "#B91C1C"]),
                    ),
                    tooltip=[
                        alt.Tooltip("Indicateur:N", title="Indicateur"),
                        alt.Tooltip("Écart:Q", title="Écart", format=".2f"),
                        alt.Tooltip("État:N", title="État"),
                    ],
                )
                .properties(height=220)
            )
            limit_line = (
                alt.Chart(pd.DataFrame({"x": [1.0]}))
                .mark_rule(color="#B91C1C", strokeDash=[5, 4])
                .encode(x="x:Q")
            )
            st.altair_chart(
                (drift_bar + limit_line).configure_view(strokeWidth=0).configure_axis(gridColor="#E5E7EB"),
                use_container_width=True,
            )


# ==============================================================================
# PAGE 4 : ASSISTANT PROCÉDURES (RAG & INCIDENTS)
# ==============================================================================
elif st.session_state["page"] == "Assistant procédures":
    render_header(
        "Assistant procédures",
        "Recherche dans les guides internes avec sources vérifiées et qualification des incidents.",
        eyebrow="Opérations · Base documentaire",
    )

    if ensure_access_ready():
        role_note = (
            "Profil Administrateur — accès aux guides opérationnels et aux contrats tarifaires."
            if detected_role == "admin"
            else "Profil Opérateur — accès aux guides opérationnels courants."
        )
        st.markdown(f'<span class="pill pill-navy">{role_note}</span>', unsafe_allow_html=True)
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        tab_proc, tab_sig = st.tabs(["Guides et procédures", "Qualifier un incident"])

        with tab_proc:
            st.caption("Questions fréquentes")
            q1, q2, q3 = st.columns(3)
            quick_q = None
            if q1.button("Horaire de la revue matinale ?", use_container_width=True):
                quick_q = "À quelle heure démarre la revue quotidienne des alertes de retard ?"
            if q2.button("Seuil de cellule de crise ?", use_container_width=True):
                quick_q = "Quand faut-il déclencher la cellule de crise logistique ?"
            if q3.button("Tarif Express Sudeste ?", use_container_width=True):
                quick_q = "Quel est le tarif du Transporteur Express Sudeste ?"

            for msg in st.session_state["chat_history"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])
                    if msg.get("sources"):
                        refs = "".join(
                            f'<span class="doc-chip">{format_doc_title(src)}</span>'
                            for src in msg["sources"]
                        )
                        st.markdown(refs, unsafe_allow_html=True)

            user_input = st.chat_input("Posez une question sur une procédure...")
            prompt = quick_q or user_input
            if prompt:
                st.session_state["chat_history"].append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)
                with st.chat_message("assistant"):
                    with st.spinner("Recherche dans les guides internes..."):
                        try:
                            rep = get_client().question(prompt)
                        except APIError as e:
                            ans, srcs = f"Impossible de répondre ({e.status_code}) : {e.detail}", []
                        except httpx.HTTPError:
                            ans, srcs = "Le service de recherche documentaire est indisponible.", []
                        else:
                            ans, srcs = rep["reponse"], rep.get("sources", [])
                    st.markdown(ans)
                    if srcs:
                        refs = "".join(
                            f'<span class="doc-chip">{format_doc_title(src)}</span>'
                            for src in srcs
                        )
                        st.markdown(refs, unsafe_allow_html=True)
                st.session_state["chat_history"].append({"role": "assistant", "content": ans, "sources": srcs})
                if quick_q:
                    st.rerun()

            if st.session_state["chat_history"]:
                if st.button("Effacer la conversation"):
                    st.session_state["chat_history"] = []
                    st.rerun()

        with tab_sig:
            with st.form("claim_clean_form"):
                msg_text = st.text_area(
                    "Description de l'incident",
                    value="Colis vers RJ bloqué au centre de tri de SP depuis 4 jours, client mécontent.",
                    max_chars=1000,
                    height=110,
                )
                go_claim = st.form_submit_button("Qualifier l'incident", type="primary")
            if go_claim:
                with st.spinner("Qualification en cours..."):
                    try:
                        sig = get_client().claim(msg_text)
                    except APIError as e:
                        st.error(f"Impossible de qualifier l'incident ({e.status_code}) : {e.detail}")
                    except httpx.HTTPError:
                        st.error("Le service est temporairement indisponible.")
                    else:
                        urg_label, pill_urg = URGENCY_LABELS.get(
                            int(sig["urgence"]), ("Standard", "pill-low")
                        )
                        cat_label = CLAIM_CATEGORY_LABELS.get(sig["categorie"], sig["categorie"])
                        state_code = sig["etat_concerne"]
                        state_disp = format_state(state_code) if state_code in STATE_NAMES else state_code
                        render_html(
                            f"""
                            <div class="panel" style="margin-top:14px;">
                                <div style="margin-bottom:12px;">
                                    <span class="pill pill-navy">{cat_label}</span>
                                    <span class="pill {pill_urg}">Urgence : {urg_label}</span>
                                    <span class="pill">Zone : {state_disp}</span>
                                </div>
                                <div style="font-size:0.93rem; color:#111827; line-height:1.55;">
                                    <strong>Action recommandée :</strong> {sig['action_suggeree']}
                                </div>
                            </div>
                            """
                        )


# ==============================================================================
# PAGE 5 : PARAMÈTRES
# ==============================================================================
elif st.session_state["page"] == "Paramètres":
    render_header(
        "Paramètres",
        "État des services, gestion du profil d'accès et mise à jour des procédures.",
        eyebrow="Opérations · Configuration",
    )

    col_access, col_status = st.columns([1.1, 1.0])

    with col_access:
        st.markdown('<div class="section-title">Profil d\'accès</div>', unsafe_allow_html=True)
        source_map = {
            "env": "Configuration automatique du serveur (.env)",
            "manual": "Accès personnalisé (session en cours)",
        }
        source_txt = source_map.get(st.session_state["key_source"], "Non configuré")
        role_display = {
            "admin": "Administrateur",
            "operateur": "Opérateur",
            "invalide": "Clé non reconnue",
        }.get(detected_role or "", "Non connecté")

        render_html(
            f"""
            <div class="panel">
                <div style="font-size:0.88rem; color:#374151; line-height:1.85;">
                    Profil actif : <strong>{role_display}</strong><br/>
                    Mode de connexion : <strong>{source_txt}</strong>
                </div>
            </div>
            """
        )

        with st.expander("Changer de profil pour cette session"):
            st.caption(
                "Optionnel : permet de basculer temporairement vers un autre profil "
                "(par exemple Administrateur) sans modifier la configuration du serveur."
            )
            with st.form("profile_override_form"):
                custom_key = st.text_input(
                    "Clé d'accès temporaire",
                    value="",
                    type="password",
                    placeholder="Saisissez une clé opérateur ou administrateur",
                )
                apply_btn = st.form_submit_button("Appliquer pour cette session", type="primary")

            if apply_btn:
                if not custom_key.strip():
                    st.warning("Veuillez saisir une clé d'accès.")
                else:
                    st.session_state["api_key"] = custom_key.strip()
                    st.session_state["key_source"] = "manual"
                    _, r_res = check_connection()
                    st.session_state["auth_role"] = r_res
                    if r_res in ("admin", "operateur"):
                        st.success(f"Profil mis à jour : {'Administrateur' if r_res == 'admin' else 'Opérateur'}.")
                        st.rerun()
                    else:
                        st.error("Cette clé n'est pas reconnue par le service.")

        if st.session_state["key_source"] == "manual" and default_key:
            if st.button("Revenir à l'accès automatique (.env)"):
                st.session_state["api_key"] = default_key
                st.session_state["key_source"] = "env"
                st.rerun()

    with col_status:
        st.markdown('<div class="section-title">État des services</div>', unsafe_allow_html=True)
        if health_info:
            ml_ok = bool(health_info.get("model_loaded"))
            doc_ok = bool(health_info.get("index_loaded"))
            render_html(
                f"""
                <div class="panel">
                    <div class="status-line">
                        <span class="dot dot-ok"></span>
                        <strong>Plateforme opérationnelle</strong>
                    </div>
                    <hr style="margin:12px 0; border:none; border-top:1px solid #F1F5F9;"/>
                    <div style="font-size:0.88rem; color:#374151; line-height:1.9;">
                        Estimation des délais : <strong>{'Disponible' if ml_ok else 'Indisponible'}</strong><br/>
                        Base des procédures : <strong>{'Disponible' if doc_ok else 'Indisponible'}</strong><br/>
                        Profil actif : <strong>{role_display}</strong>
                    </div>
                </div>
                """
            )
        else:
            render_html(
                """
                <div class="action-banner banner-high" style="margin-top:0;">
                    <strong>Service indisponible.</strong> La plateforme ne répond pas actuellement.
                </div>
                """
            )

    st.divider()
    st.markdown('<div class="section-title">Mise à jour des procédures</div>', unsafe_allow_html=True)
    st.caption("Action réservée au profil Administrateur : actualise l'ensemble des guides internes.")
    if st.button("Mettre à jour les procédures"):
        with st.spinner("Actualisation des procédures en cours..."):
            try:
                res_re = get_client().reindex()
            except APIError as e:
                if e.status_code == 403:
                    st.warning("Accès réservé au profil Administrateur.")
                else:
                    st.error(f"Impossible d'actualiser les procédures ({e.status_code}) : {e.detail}")
            except httpx.HTTPError:
                st.error("Le service est temporairement indisponible.")
            else:
                st.success(f"Base des procédures mise à jour ({res_re['morceaux']} sections enregistrées).")
                removed = res_re.get("phrases_retirees") or []
                if removed:
                    st.info(
                        f"{len(removed)} passage(s) non conforme(s) ont été écartés automatiquement "
                        "lors de la mise à jour."
                    )
