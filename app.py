"""
agentemed — Interfaz Profesional Minimalista Azul-Verde
- Vista Examen (Formulario interactivo paso a paso, simulacro cronometrado, pista, consulta en línea y exportación)
- Vista Chat en Vivo (Tutor socrático / Chat clínico en streaming estilo Gemini/ChatGPT con respuesta y contexto)
Banco precargado: 4,420 preguntas oficiales (Residentado Médico CONAREME/EXUN 2015–2025 + ENAM ASPEFAM 2020–2026).
"""

from __future__ import annotations

import html
import json
import os
import random
import re
import time
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from src.deepseek_agent import DeepSeekMedicalAgent, load_cache, save_cache
from src.exporter import (
    export_bank_to_excel,
    export_exam_html,
    export_simulacro_markdown,
)
from src.parser import (
    parse_medical_exam_pdf_with_report,
    parse_pdf_folder,
    parse_zip_of_pdfs,
)
from src.rag_engine import MedicalExamRAG, bank_signature

# ---------------------------------------------------------------------------
# Configuración de página
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="agentemed",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# CSS Profesional Minimalista Azul–Verde (inspirado en las vistas de referencia)
# ---------------------------------------------------------------------------
AGENTEMED_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --am-navy: #0B3D60;
        --am-blue: #0284C7;
        --am-teal: #0D9488;
        --am-emerald: #10B981;
        --am-grad: linear-gradient(135deg, #0B4F6C 0%, #0D9488 100%);
        --am-grad-hover: linear-gradient(135deg, #083B52 0%, #0A7A70 100%);
        --am-bg: #F4F7FA;
        --am-surface: #FFFFFF;
        --am-border: #E2E8F0;
        --am-ink: #0F172A;
        --am-muted: #64748B;
        --am-tint: #F0FDFA;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    .stApp {
        background-color: var(--am-bg);
        color: var(--am-ink);
    }

    /* Limpiar espacio superior sin ocultar el botón de colapsar sidebar */
    header[data-testid="stHeader"] {
        background: rgba(244, 247, 250, 0.0);
        height: 2.2rem;
    }
    .block-container {
        padding-top: 1.1rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1180px;
    }

    /* Sidebar blanco limpio tipo SaaS */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid var(--am-border);
    }
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 1.1rem;
    }

    /* Marca en Sidebar */
    .am-brand-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding-bottom: 0.9rem;
        margin-bottom: 0.9rem;
        border-bottom: 1px solid #F1F5F9;
    }
    .am-brand-left {
        display: flex;
        align-items: center;
        gap: 0.6rem;
    }
    .am-brand-icon {
        width: 34px;
        height: 34px;
        border-radius: 10px;
        background: var(--am-grad);
        color: #FFFFFF;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 1rem;
        box-shadow: 0 3px 10px rgba(13, 148, 136, 0.28);
    }
    .am-brand-name {
        font-size: 1.18rem;
        font-weight: 800;
        color: var(--am-navy);
        letter-spacing: -0.4px;
    }
    .am-brand-name span {
        color: var(--am-teal);
    }
    .am-badge-pill {
        background: #ECFEFF;
        color: #0E7490;
        border: 1px solid #CFFAFE;
        border-radius: 999px;
        padding: 0.16rem 0.6rem;
        font-size: 0.72rem;
        font-weight: 700;
    }

    .am-side-label {
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        color: #94A3B8;
        margin: 0.9rem 0 0.45rem 0;
    }

    /* Tarjeta de archivo fuente en Sidebar */
    .am-file-chip {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.55rem 0.72rem;
        margin-bottom: 0.45rem;
        display: flex;
        align-items: center;
        gap: 0.55rem;
    }
    .am-file-ico {
        font-size: 1rem;
        color: var(--am-teal);
    }
    .am-file-title {
        font-size: 0.8rem;
        font-weight: 600;
        color: #1E293B;
        line-height: 1.25;
        word-break: break-word;
    }
    .am-file-meta {
        font-size: 0.71rem;
        color: #0D9488;
        font-weight: 600;
    }

    /* Widget de Dominio del Tema (pie del sidebar) */
    .am-mastery-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.8rem 0.9rem;
        margin-top: 0.8rem;
    }
    .am-mastery-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.8rem;
        font-weight: 600;
        color: #334155;
        margin-bottom: 0.45rem;
    }
    .am-mastery-bar {
        width: 100%;
        height: 7px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
        margin-bottom: 0.55rem;
    }
    .am-mastery-fill {
        height: 100%;
        background: var(--am-grad);
        border-radius: 999px;
        transition: width 0.3s ease;
    }
    .am-level-pill {
        display: inline-block;
        background: #E0F2FE;
        color: #0B4F6C;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.16rem 0.58rem;
        border-radius: 999px;
    }

    /* Barra superior blanca limpia */
    .am-topbar {
        background: #FFFFFF;
        border: 1px solid var(--am-border);
        border-radius: 14px;
        padding: 0.7rem 1.15rem;
        margin-bottom: 1.1rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
    }
    .am-topbar-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #0F172A;
        display: flex;
        align-items: center;
        gap: 0.55rem;
        flex-wrap: wrap;
    }
    .am-topbar-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.1rem;
    }
    .am-live-dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #10B981;
        display: inline-block;
        box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.22);
    }
    .am-green-pill {
        background: #ECFDF5;
        color: #047857;
        border: 1px solid #A7F3D0;
        border-radius: 999px;
        padding: 0.16rem 0.65rem;
        font-size: 0.76rem;
        font-weight: 700;
    }
    .am-prog-wrap {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        font-size: 0.82rem;
        font-weight: 600;
        color: #475569;
    }
    .am-prog-track {
        width: 130px;
        height: 7px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: hidden;
    }
    .am-prog-inner {
        height: 100%;
        background: var(--am-grad);
        border-radius: 999px;
    }

    /* Tarjetas contenedoras nativas de Streamlit (st.container(border=True)) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 16px !important;
        box-shadow: 0 2px 12px rgba(11, 61, 96, 0.04) !important;
        padding: 0.35rem 0.55rem !important;
    }

    /* Etiqueta superior de pregunta */
    .am-q-kicker {
        font-size: 0.73rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #0D9488;
    }
    .am-q-stem {
        font-size: 1.07rem;
        font-weight: 700;
        line-height: 1.52;
        color: #0F172A;
        margin: 0.45rem 0 0.95rem 0;
    }

    /* Feedback AI dentro de la tarjeta de examen */
    .am-fb-ok {
        background: #ECFDF5;
        border: 1px solid #A7F3D0;
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        margin-top: 0.75rem;
        display: flex;
        gap: 0.8rem;
        align-items: flex-start;
    }
    .am-fb-err {
        background: #FEF2F2;
        border: 1px solid #FECACA;
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        margin-top: 0.75rem;
        display: flex;
        gap: 0.8rem;
        align-items: flex-start;
    }
    .am-fb-hint {
        background: #F0FDFA;
        border: 1px dashed #14B8A6;
        border-radius: 12px;
        padding: 0.8rem 1rem;
        margin: 0.55rem 0;
        color: #115E59;
        font-size: 0.9rem;
    }
    .am-ai-circle {
        min-width: 30px;
        width: 30px;
        height: 30px;
        border-radius: 50%;
        background: var(--am-grad);
        color: #FFFFFF;
        font-size: 0.74rem;
        font-weight: 800;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 2px 6px rgba(13, 148, 136, 0.25);
        margin-top: 2px;
    }
    .am-ai-circle-ok {
        background: linear-gradient(135deg, #059669 0%, #10B981 100%);
    }
    .am-ai-circle-err {
        background: linear-gradient(135deg, #DC2626 0%, #EF4444 100%);
    }
    .am-fb-title-ok {
        font-weight: 700;
        color: #047857;
        font-size: 0.95rem;
        margin-bottom: 0.2rem;
    }
    .am-fb-title-err {
        font-weight: 700;
        color: #B91C1C;
        font-size: 0.95rem;
        margin-bottom: 0.2rem;
    }
    .am-fb-body {
        font-size: 0.9rem;
        line-height: 1.5;
        color: #1E293B;
    }
    .am-fb-ref {
        font-size: 0.77rem;
        color: #0F766E;
        font-weight: 600;
        margin-top: 0.35rem;
    }

    /* Burbujas del Chat en Vivo */
    .am-user-row {
        display: flex;
        justify-content: flex-end;
        margin: 0.85rem 0;
    }
    .am-user-bubble {
        background: linear-gradient(135deg, #0B5C8A 0%, #0D9488 100%);
        color: #FFFFFF;
        padding: 0.85rem 1.15rem;
        border-radius: 16px 16px 4px 16px;
        max-width: 76%;
        font-size: 0.94rem;
        line-height: 1.5;
        box-shadow: 0 4px 14px rgba(11, 92, 138, 0.22);
        word-wrap: break-word;
    }
    .am-ai-card-hdr {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.4rem;
        padding-bottom: 0.45rem;
        margin-bottom: 0.55rem;
        border-bottom: 1px solid #F1F5F9;
    }
    .am-ai-tag {
        background: #ECFDF5;
        color: #047857;
        border-radius: 999px;
        padding: 0.16rem 0.62rem;
        font-size: 0.74rem;
        font-weight: 700;
    }
    .am-ai-ref {
        font-size: 0.76rem;
        color: #64748B;
        font-weight: 500;
    }

    /* Botones generales y botones primarios azul-verde */
    div.stButton > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        font-size: 0.87rem !important;
        border: 1px solid #E2E8F0 !important;
        background-color: #FFFFFF !important;
        color: #1E293B !important;
        transition: all 0.16s ease !important;
    }
    div.stButton > button:hover {
        border-color: #0D9488 !important;
        color: #0B4F6C !important;
        background-color: #F0FDFA !important;
    }
    div.stButton > button[kind="primary"] {
        background: var(--am-grad) !important;
        color: #FFFFFF !important;
        border: none !important;
        box-shadow: 0 3px 10px rgba(13, 148, 136, 0.24) !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background: var(--am-grad-hover) !important;
        color: #FFFFFF !important;
    }

    /* Botones de opciones dentro del formulario de preguntas: alineados a la izquierda */
    .am-opt-zone div.stButton > button {
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 0.78rem 1.05rem !important;
        border-radius: 12px !important;
        font-weight: 500 !important;
        font-size: 0.94rem !important;
        line-height: 1.4 !important;
        white-space: normal !important;
        height: auto !important;
        min-height: 48px !important;
    }
    .am-opt-zone div.stButton > button[kind="primary"] {
        background: #F0FDFA !important;
        color: #0B3D60 !important;
        border: 2px solid #0D9488 !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 8px rgba(13, 148, 136, 0.12) !important;
    }

    /* Botón oscuro "Consultar" dentro del formulario en línea */
    div[data-testid="stFormSubmitButton"] > button {
        background: #0B3D60 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        width: 100%;
    }
    div[data-testid="stFormSubmitButton"] > button:hover {
        background: #0D9488 !important;
    }

    /* Chat input moderno estilo Gemini/ChatGPT */
    div[data-testid="stChatInput"] {
        background: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-radius: 16px;
        box-shadow: 0 4px 18px rgba(11, 61, 96, 0.08);
    }
    div[data-testid="stChatInput"] button {
        background: var(--am-grad) !important;
        color: #FFFFFF !important;
        border-radius: 10px !important;
    }

    /* Bienvenida elegante cuando el chat está vacío */
    .am-welcome {
        text-align: center;
        padding: 2.2rem 1rem 1.2rem 1rem;
    }
    .am-welcome-icon {
        width: 54px;
        height: 54px;
        border-radius: 16px;
        background: var(--am-grad);
        color: #FFFFFF;
        font-size: 1.5rem;
        font-weight: 800;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 0.75rem;
        box-shadow: 0 8px 22px rgba(13, 148, 136, 0.28);
    }
    .am-welcome h2 {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0B3D60;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.4px;
    }
    .am-welcome p {
        color: #64748B;
        font-size: 0.93rem;
        max-width: 560px;
        margin: 0 auto;
        line-height: 1.5;
    }
</style>
"""
st.markdown(AGENTEMED_CSS, unsafe_allow_html=True)

DATA_PATH = os.path.join("data", "banco_maestro.json")
PDF_FOLDER = os.path.join("data", "pdfs")
CACHE_PATH = os.path.join("data", "cache_respuestas.json")


# ---------------------------------------------------------------------------
# Carga y estado
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Cargando banco médico de agentemed...")
def load_initial_bank(json_path: str, pdf_folder: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    bank: list[dict[str, Any]] = []
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                bank = json.load(f)
        except Exception:
            bank = []
    folder_qs, folder_reps = parse_pdf_folder(pdf_folder)
    if folder_qs:
        existing_ids = {q["id"] for q in bank}
        for q in folder_qs:
            if q["id"] not in existing_ids:
                bank.append(q)
                existing_ids.add(q["id"])
    return bank, folder_reps


def persist_bank_safe(bank: list[dict[str, Any]], path: str = DATA_PATH) -> bool:
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(bank, f, ensure_ascii=False, separators=(",", ":"))
        return True
    except Exception:
        return False


def get_secret_api_key() -> str:
    env_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("DEEPSEEK_API_KEY", "")).strip()
    except Exception:
        return ""


def get_cached_rag(bank: list[dict[str, Any]]) -> MedicalExamRAG:
    sig = bank_signature(bank)
    if st.session_state.get("rag_sig") != sig or "rag_obj" not in st.session_state:
        st.session_state.rag_obj = MedicalExamRAG(bank)
        st.session_state.rag_sig = sig
    return st.session_state.rag_obj


def _make_initial_exam(bank: list[dict[str, Any]], n: int = 10) -> list[dict[str, Any]]:
    if not bank:
        return []
    # Preferimos incluir primero preguntas con clave oficial o recientes para una experiencia inmediata
    official = [q for q in bank if q.get("clave_oficial")]
    pool = official if len(official) >= n else list(bank)
    picked = random.sample(pool, min(n, len(pool)))
    return picked


def init_state() -> None:
    if "bank" not in st.session_state:
        loaded_bank, reps = load_initial_bank(DATA_PATH, PDF_FOLDER)
        st.session_state.bank = loaded_bank
        st.session_state.last_ingest_report = reps
    if "cache_sol" not in st.session_state:
        st.session_state.cache_sol = load_cache(CACHE_PATH)
    if "api_key" not in st.session_state:
        st.session_state.api_key = get_secret_api_key()
    if "model_option" not in st.session_state:
        st.session_state.model_option = "deepseek-chat"
    if "view" not in st.session_state:
        st.session_state.view = "exam"  # "exam" | "chat" | "analytics"
    if "uploaded_docs_meta" not in st.session_state:
        st.session_state.uploaded_docs_meta = []

    # Progreso y dominio
    if "answered_total" not in st.session_state:
        st.session_state.answered_total = 0
    if "answered_correct" not in st.session_state:
        st.session_state.answered_correct = 0
    if "streak" not in st.session_state:
        st.session_state.streak = 0
    if "wrong_ids" not in st.session_state:
        st.session_state.wrong_ids = []
    if "flagged_ids" not in st.session_state:
        st.session_state.flagged_ids = set()

    # Estado Vista Examen
    if "exam_title" not in st.session_state:
        st.session_state.exam_title = "Banco Oficial ENAM & Residentado"
    if "exam_agent_mode" not in st.session_state:
        st.session_state.exam_agent_mode = "Tutor Interactivo (Paso a paso)"
    if "exam_questions" not in st.session_state:
        st.session_state.exam_questions = _make_initial_exam(st.session_state.bank, 10)
    if "exam_idx" not in st.session_state:
        st.session_state.exam_idx = 0
    if "exam_answers" not in st.session_state:
        st.session_state.exam_answers = {}
    if "exam_checked" not in st.session_state:
        st.session_state.exam_checked = {}
    if "exam_started_at" not in st.session_state:
        st.session_state.exam_started_at = time.time()
    if "exam_duration_min" not in st.session_state:
        st.session_state.exam_duration_min = 15
    if "exam_finished" not in st.session_state:
        st.session_state.exam_finished = False
    if "exam_result" not in st.session_state:
        st.session_state.exam_result = None
    if "hints_cache" not in st.session_state:
        st.session_state.hints_cache = {}
    if "twin_cache" not in st.session_state:
        st.session_state.twin_cache = {}
    if "inline_qa" not in st.session_state:
        st.session_state.inline_qa = {}  # qid -> list of (q_user, a_ai)

    # Estado Vista Chat en Vivo (multi-sesión)
    if "chat_sessions" not in st.session_state:
        st.session_state.chat_sessions = {
            "ses_1": {
                "title": "Sesión Clínica Principal",
                "messages": [],
                "created_at": datetime.now().strftime("%H:%M"),
            }
        }
    if "active_session_id" not in st.session_state:
        st.session_state.active_session_id = "ses_1"
    if "chat_filter_cat" not in st.session_state:
        st.session_state.chat_filter_cat = "Todas"
    if "chat_filter_esp" not in st.session_state:
        st.session_state.chat_filter_esp = "Todas"
    if "pending_chat_prompt" not in st.session_state:
        st.session_state.pending_chat_prompt = None
    if "history_scores" not in st.session_state:
        st.session_state.history_scores = []


init_state()

bank_all = st.session_state.bank
categories_loaded = sorted(list({q.get("categoria", "Banco Médico") for q in bank_all}))
specialties_loaded = sorted(list({q.get("especialidad", "Medicina Interna") for q in bank_all}))
exams_loaded = sorted(list({q["examen"] for q in bank_all}))
years_avail = sorted(list({int(q.get("anio", 2025)) for q in bank_all})) if bank_all else [2025]
min_yr, max_yr = min(years_avail), max(years_avail)
res_count = sum(1 for q in bank_all if "Residentado" in q.get("categoria", ""))
enam_count = sum(1 for q in bank_all if "ENAM" in q.get("categoria", ""))


def get_agent(model_override: str | None = None) -> DeepSeekMedicalAgent | None:
    key = st.session_state.get("api_key", "").strip()
    if not key:
        st.warning("Configura tu **DeepSeek API Key** haciendo clic en el botón **⚙️ API / Modelo** en la esquina superior derecha.")
        return None
    return DeepSeekMedicalAgent(api_key=key, model=model_override or st.session_state.model_option)


def record_mastery(qid: str, is_correct: bool) -> None:
    st.session_state.answered_total += 1
    if is_correct:
        st.session_state.answered_correct += 1
        st.session_state.streak += 1
    else:
        st.session_state.streak = 0
        if qid not in st.session_state.wrong_ids:
            st.session_state.wrong_ids.append(qid)


def render_settings_popover() -> None:
    has_key = bool(st.session_state.api_key.strip())
    label = "⚙️ DeepSeek" if has_key else "🔑 Configurar API"
    with st.popover(label, use_container_width=True):
        st.markdown("##### Conexión DeepSeek IA")
        api_in = st.text_input(
            "DeepSeek API Key",
            value=st.session_state.api_key,
            type="password",
            placeholder="sk-...",
            key="pop_api_key",
        )
        if api_in != st.session_state.api_key:
            st.session_state.api_key = api_in.strip()

        mod_in = st.selectbox(
            "Modelo activo",
            options=["deepseek-chat", "deepseek-reasoner"],
            index=0 if st.session_state.model_option == "deepseek-chat" else 1,
            format_func=lambda m: "deepseek-chat (V3 · Rápido)" if m == "deepseek-chat" else "deepseek-reasoner (R1 · Razonamiento)",
            key="pop_model_sel",
        )
        st.session_state.model_option = mod_in

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Probar conexión", key="pop_test_api", use_container_width=True):
                ag = get_agent()
                if ag:
                    with st.spinner("Conectando..."):
                        ok, msg = ag.test_connection()
                    (st.success if ok else st.error)(msg)
        with c2:
            if st.button("📊 Banco & Datos", key="pop_open_analytics", use_container_width=True):
                st.session_state.view = "analytics"
                st.rerun()

        st.caption(f"Caché IA local: **{len(st.session_state.cache_sol)}** soluciones · Errores guardados: **{len(st.session_state.wrong_ids)}**")


def render_export_popover(exam_qs: list[dict[str, Any]], chat_msgs: list[dict[str, Any]]) -> None:
    with st.popover("⬇ Exportar Resumen", use_container_width=True):
        st.markdown("##### Descargas listas para estudiar")
        if exam_qs:
            html_blank = export_exam_html(st.session_state.exam_title, exam_qs, st.session_state.cache_sol, include_solutions=False)
            html_sol = export_exam_html(st.session_state.exam_title, exam_qs, st.session_state.cache_sol, include_solutions=True)
            st.download_button(
                "📄 Examen sin claves (.html / PDF)",
                data=html_blank,
                file_name="agentemed_examen.html",
                mime="text/html",
                use_container_width=True,
            )
            st.download_button(
                "✅ Solucionario + Contexto (.html)",
                data=html_sol,
                file_name="agentemed_solucionario.html",
                mime="text/html",
                use_container_width=True,
            )
            st.download_button(
                "📊 Examen en Excel (.xlsx)",
                data=export_bank_to_excel(exam_qs, st.session_state.cache_sol),
                file_name="agentemed_examen.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        if chat_msgs:
            md_lines = [f"# agentemed — Resumen de Sesión Clínica\n"]
            for m in chat_msgs:
                who = "Estudiante" if m["role"] == "user" else "agentemed (IA)"
                md_lines.append(f"### {who}\n{m['content']}\n")
            st.download_button(
                "💬 Resumen del Chat (.md)",
                data="\n---\n".join(md_lines),
                file_name="agentemed_chat_resumen.md",
                mime="text/markdown",
                use_container_width=True,
            )


def process_uploaded_files(files: list[Any]) -> int:
    by_id = {q["id"]: q for q in st.session_state.bank}
    added = 0
    for uf in files:
        raw = uf.read()
        size_mb = round(len(raw) / (1024 * 1024), 1)
        if uf.name.lower().endswith(".pdf"):
            pqs, _ = parse_medical_exam_pdf_with_report(raw, exam_name=uf.name.rsplit(".", 1)[0])
        elif uf.name.lower().endswith(".zip"):
            pqs, _ = parse_zip_of_pdfs(raw)
        elif uf.name.lower().endswith(".json"):
            loaded = json.loads(raw.decode("utf-8"))
            pqs = loaded if isinstance(loaded, list) else []
        else:
            pqs = []

        file_added = 0
        for q in pqs:
            if q.get("id") and q["id"] not in by_id:
                by_id[q["id"]] = q
                added += 1
                file_added += 1
        st.session_state.uploaded_docs_meta.append(
            {"name": uf.name, "info": f"{size_mb} MB · +{file_added} pregs"}
        )

    if added > 0:
        st.session_state.bank = list(by_id.values())
        persist_bank_safe(st.session_state.bank, DATA_PATH)
    return added


# ===========================================================================
# SIDEBAR DINÁMICO (se adapta fielmente a Vista Examen o Vista Chat en Vivo)
# ===========================================================================
with st.sidebar:
    badge_txt = "Examen" if st.session_state.view == "exam" else ("Chat" if st.session_state.view == "chat" else "Datos")
    st.markdown(
        f"""
        <div class="am-brand-row">
            <div class="am-brand-left">
                <div class="am-brand-icon">M</div>
                <div class="am-brand-name">agente<span>med</span></div>
            </div>
            <span class="am-badge-pill">{badge_txt}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ----- SIDEBAR MODO EXAMEN (Igual a la Imagen 1) -----
    if st.session_state.view == "exam":
        st.markdown('<div class="am-side-label">Material de Estudio</div>', unsafe_allow_html=True)
        up_side = st.file_uploader(
            "Arrastra tu PDF o ZIP de exámenes",
            type=["pdf", "zip", "json"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            key="side_exam_uploader",
        )
        if up_side:
            if st.button(f"📥 Integrar {len(up_side)} archivo(s)", use_container_width=True):
                with st.spinner("Extrayendo preguntas con pypdfium2..."):
                    n_add = process_uploaded_files(up_side)
                st.success(f"+{n_add} preguntas integradas.")
                st.rerun()

        st.markdown(
            f"""
            <div class="am-file-chip">
                <span class="am-file-ico">📄</span>
                <div>
                    <div class="am-file-title">Banco_Oficial_Medicina.json</div>
                    <div class="am-file-meta">✓ {len(bank_all):,} preguntas (34 exámenes)</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for doc_m in st.session_state.uploaded_docs_meta[-2:]:
            st.markdown(
                f"""
                <div class="am-file-chip">
                    <span class="am-file-ico">📎</span>
                    <div>
                        <div class="am-file-title">{html.escape(doc_m['name'])}</div>
                        <div class="am-file-meta">✓ {html.escape(doc_m['info'])}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown('<div class="am-side-label">Configuración del Examen</div>', unsafe_allow_html=True)

        cfg_mode = st.selectbox(
            "Modo del Agente",
            options=["Tutor Interactivo (Paso a paso)", "Simulacro Cronometrado"],
            index=0 if st.session_state.exam_agent_mode.startswith("Tutor") else 1,
            key="cfg_mode",
        )
        cfg_n = st.number_input("Preguntas", min_value=1, max_value=100, value=10, step=1, key="cfg_n")
        cfg_cat = st.selectbox("Fuente / Nivel", ["Todas (ENAM + Residentado)"] + categories_loaded, key="cfg_cat")
        cfg_esp = st.selectbox("Especialidad", ["Todas las áreas"] + specialties_loaded, key="cfg_esp")
        cfg_topic = st.text_input("Tema opcional", placeholder="Ej: preeclampsia, anemia, EKG...", key="cfg_topic")

        st.markdown('<div class="am-side-label">Tipo de Selección</div>', unsafe_allow_html=True)
        tp_c1, tp_c2 = st.columns(2)
        with tp_c1:
            cfg_official = st.checkbox("Claves oficiales", value=False, key="cfg_off")
        with tp_c2:
            cfg_errors = st.checkbox(f"Mis errores ({len(st.session_state.wrong_ids)})", value=False, key="cfg_err")

        st.write("")
        if st.button("✨ Generar Nuevo Examen", type="primary", use_container_width=True, key="btn_gen_exam"):
            pool = list(bank_all)
            if cfg_errors and st.session_state.wrong_ids:
                wset = set(st.session_state.wrong_ids)
                pool = [q for q in pool if q["id"] in wset]
            else:
                if not cfg_cat.startswith("Todas"):
                    pool = [q for q in pool if q.get("categoria") == cfg_cat]
                if not cfg_esp.startswith("Todas"):
                    pool = [q for q in pool if q.get("especialidad") == cfg_esp]
                if cfg_official:
                    pool = [q for q in pool if q.get("clave_oficial")]
                if cfg_topic.strip():
                    kw = cfg_topic.strip().lower()
                    pool = [
                        q for q in pool
                        if kw in q["enunciado"].lower()
                        or any(kw in v.lower() for v in q["opciones"].values())
                    ]

            if not pool:
                st.warning("No hay preguntas con esa combinación de filtros. Amplía tu selección.")
            else:
                random.shuffle(pool)
                picked = pool[: int(cfg_n)]
                title_parts = []
                if cfg_errors and st.session_state.wrong_ids:
                    title_parts.append("Repaso de Errores")
                else:
                    if not cfg_esp.startswith("Todas"):
                        title_parts.append(cfg_esp)
                    elif not cfg_cat.startswith("Todas"):
                        title_parts.append(cfg_cat.split("(")[0].strip())
                    else:
                        title_parts.append("ENAM & Residentado")
                    if cfg_topic.strip():
                        title_parts.append(cfg_topic.strip().capitalize())

                st.session_state.exam_title = " · ".join(title_parts)
                st.session_state.exam_agent_mode = cfg_mode
                st.session_state.exam_questions = picked
                st.session_state.exam_idx = 0
                st.session_state.exam_answers = {}
                st.session_state.exam_checked = {}
                st.session_state.exam_started_at = time.time()
                st.session_state.exam_duration_min = max(10, int(len(picked) * 1.5))
                st.session_state.exam_finished = False
                st.session_state.exam_result = None
                st.rerun()

    # ----- SIDEBAR MODO CHAT EN VIVO (Igual a la Imagen 2) -----
    elif st.session_state.view == "chat":
        if st.button("+ Nueva Sesión de Estudio", type="primary", use_container_width=True, key="btn_new_chat"):
            new_id = f"ses_{int(time.time() * 1000)}"
            st.session_state.chat_sessions[new_id] = {
                "title": f"Nueva sesión · {datetime.now().strftime('%H:%M')}",
                "messages": [],
                "created_at": datetime.now().strftime("%H:%M"),
            }
            st.session_state.active_session_id = new_id
            st.rerun()

        st.markdown('<div class="am-side-label">Fuentes en Contexto</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="am-file-chip">
                <span class="am-file-ico">🏥</span>
                <div>
                    <div class="am-file-title">Residentado_CONAREME_2015-25.pdf</div>
                    <div class="am-file-meta">✓ {res_count:,} preguntas activas</div>
                </div>
            </div>
            <div class="am-file-chip">
                <span class="am-file-ico">🩺</span>
                <div>
                    <div class="am-file-title">ENAM_ASPEFAM_2020-2026.pdf</div>
                    <div class="am-file-meta">✓ {enam_count:,} preguntas activas</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Filtro compacto de enfoque para RAG en Chat
        st.session_state.chat_filter_esp = st.selectbox(
            "Enfoque del banco",
            ["Todas"] + specialties_loaded,
            index=(["Todas"] + specialties_loaded).index(st.session_state.chat_filter_esp)
            if st.session_state.chat_filter_esp in (["Todas"] + specialties_loaded)
            else 0,
            key="chat_side_esp",
        )

        st.markdown('<div class="am-side-label">Historial Reciente</div>', unsafe_allow_html=True)
        sess_items = list(st.session_state.chat_sessions.items())[::-1]
        for sid, sdata in sess_items[:7]:
            is_act = sid == st.session_state.active_session_id
            prefix = "🟢 " if is_act else "💬 "
            if st.button(
                f"{prefix}{sdata['title'][:32]}",
                key=f"sel_ses_{sid}",
                use_container_width=True,
                type="primary" if is_act else "secondary",
            ):
                st.session_state.active_session_id = sid
                st.rerun()

        # Widget inferior "Dominio del tema" (exactamente como en Imagen 2)
        tot_a = st.session_state.answered_total
        cor_a = st.session_state.answered_correct
        pct_dom = int(round((cor_a / tot_a) * 100)) if tot_a > 0 else 0
        lvl = "Avanzado" if pct_dom >= 80 and tot_a >= 5 else ("Intermedio" if pct_dom >= 50 and tot_a >= 2 else "En progreso")
        st.markdown(
            f"""
            <div class="am-mastery-box">
                <div class="am-mastery-top">
                    <span>Dominio del tema</span>
                    <span><strong>{pct_dom}%</strong> ({cor_a}/{tot_a})</span>
                </div>
                <div class="am-mastery-bar">
                    <div class="am-mastery-fill" style="width: {pct_dom}%;"></div>
                </div>
                <span class="am-level-pill">Nivel: {lvl}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ----- SIDEBAR MODO ANALÍTICA / BANCO -----
    else:
        if st.button("📝 Volver a Vista Examen", type="primary", use_container_width=True):
            st.session_state.view = "exam"
            st.rerun()
        if st.button("💬 Ir al Chat en Vivo", use_container_width=True):
            st.session_state.view = "chat"
            st.rerun()
        st.markdown('<div class="am-side-label">Resumen del Banco</div>', unsafe_allow_html=True)
        st.metric("Preguntas totales", f"{len(bank_all):,}")
        st.metric("Exámenes únicos", len(exams_loaded))
        st.metric("Soluciones en caché IA", len(st.session_state.cache_sol))


# ===========================================================================
# VISTA 1: FORMULARIO DE PREGUNTAS (EXACTA A IMAGEN 1 EN AZUL–VERDE)
# ===========================================================================
if st.session_state.view == "exam":
    qs = st.session_state.exam_questions
    total_q = len(qs)
    cur_idx = min(st.session_state.exam_idx, max(0, total_q - 1))
    st.session_state.exam_idx = cur_idx

    # Cálculo de barra de progreso y cronómetro
    done_cnt = len(st.session_state.exam_answers)
    pct_prog = int(round((done_cnt / max(1, total_q)) * 100))
    elapsed_sec = int(time.time() - st.session_state.exam_started_at)
    rem_sec = max(0, st.session_state.exam_duration_min * 60 - elapsed_sec)
    mm, ss = divmod(rem_sec, 60)

    # Top bar limpia (Título + Pill Pregunta X de N + Progreso + Timer + Botón Chat + API)
    tb1, tb2, tb3 = st.columns([5.3, 1.45, 1.25])
    with tb1:
        st.markdown(
            f"""
            <div class="am-topbar" style="margin-bottom:0.4rem;">
                <div class="am-topbar-title">
                    <span>Evaluación: {html.escape(st.session_state.exam_title)}</span>
                    <span class="am-green-pill">Pregunta {cur_idx + 1 if total_q else 0} de {total_q}</span>
                </div>
                <div class="am-prog-wrap">
                    <div class="am-prog-track"><div class="am-prog-inner" style="width:{pct_prog}%;"></div></div>
                    <span>{pct_prog}%</span>
                    <span>⏱ {mm:02d}:{ss:02d}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with tb2:
        st.write("")
        if st.button("💬 Chat en Vivo", use_container_width=True, key="top_go_chat"):
            st.session_state.view = "chat"
            st.rerun()
    with tb3:
        st.write("")
        render_settings_popover()

    if not qs:
        st.info("Usa el panel izquierdo para configurar y generar un examen desde tus 4,420 preguntas.")

    # ----- PANTALLA DE RESULTADOS AL FINALIZAR -----
    elif st.session_state.exam_finished and st.session_state.exam_result:
        res = st.session_state.exam_result
        with st.container(border=True):
            st.markdown(f"### 🏆 Resultados — {st.session_state.exam_title}")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Puntaje", f"{res['correct']} / {res['total']}")
            r2.metric("Porcentaje", f"{res['pct']:.1f}%")
            r3.metric("Nota (0-20)", f"{(res['pct'] / 5.0):.2f}")
            r4.metric("Tiempo", f"{res['elapsed_min']} min")

            df_r = pd.DataFrame(
                [
                    {"Especialidad": it["especialidad"], "Estado": "Correcta" if it["is_correct"] else "Incorrecta"}
                    for it in res["items"]
                ]
            )
            fig_r = px.histogram(
                df_r,
                x="Especialidad",
                color="Estado",
                barmode="group",
                color_discrete_map={"Correcta": "#10B981", "Incorrecta": "#0B3D60"},
                title="Desempeño por Especialidad",
            )
            fig_r.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=300)
            st.plotly_chart(fig_r, use_container_width=True)

            d1, d2, d3 = st.columns(3)
            with d1:
                md_rep = export_simulacro_markdown(
                    st.session_state.exam_title, res["items"], res["pct"], res["correct"], res["total"]
                )
                st.download_button(
                    "📄 Cuaderno de Repaso (.md)",
                    data=md_rep,
                    file_name="agentemed_repaso.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            with d2:
                html_sol = export_exam_html(
                    st.session_state.exam_title,
                    [it["question"] for it in res["items"]],
                    st.session_state.cache_sol,
                    include_solutions=True,
                )
                st.download_button(
                    "🖨️ Solucionario Imprimible (.html)",
                    data=html_sol,
                    file_name="agentemed_solucionario.html",
                    mime="text/html",
                    use_container_width=True,
                )
            with d3:
                if st.button("🔁 Volver a las preguntas", type="primary", use_container_width=True):
                    st.session_state.exam_finished = False
                    st.rerun()

        only_err = st.checkbox("Mostrar solo preguntas incorrectas", value=False)
        for i_r, it in enumerate(res["items"], 1):
            if only_err and it["is_correct"]:
                continue
            qr = it["question"]
            sol = it["solution"] or {}
            ico = "✅" if it["is_correct"] else "❌"
            with st.expander(
                f"{ico} Pregunta {i_r:02d} · {qr['examen']} #{qr['numero']} · Tu respuesta: {it['user_answer']} | Clave: {it['correct_key']}",
                expanded=not it["is_correct"],
            ):
                st.markdown(f"**{qr['enunciado']}**")
                for k_o, v_o in sorted(qr["opciones"].items()):
                    mark = " ✅" if k_o == it["correct_key"] else (" ❌" if k_o == it["user_answer"] else "")
                    st.markdown(f"- **{k_o})** {v_o}{mark}")
                ctx = sol.get("contexto_clinico") or sol.get("razonamiento_clinico") or ""
                if ctx:
                    st.info(f"**Contexto clínico:** {ctx}")
                perla = sol.get("perla_examen") or ""
                if perla:
                    st.success(f"**Perla clave:** {perla}")

    # ----- TARJETA INTERACTIVA DE PREGUNTA (EXACTA A IMAGEN 1) -----
    else:
        q = qs[cur_idx]
        qid = q["id"]
        is_tutor_mode = st.session_state.exam_agent_mode.startswith("Tutor")
        selected_opt = st.session_state.exam_answers.get(qid)
        checked_state = st.session_state.exam_checked.get(qid)  # True | False | None
        sol_cached = st.session_state.cache_sol.get(qid)
        correct_key = q.get("clave_oficial") or (sol_cached.get("clave_correcta") if sol_cached else None)

        # Centrado elegante
        _, mid_col, _ = st.columns([0.4, 9.2, 0.4])
        with mid_col:
            # --- 1. TARJETA PRINCIPAL DE LA PREGUNTA ---
            with st.container(border=True):
                h_l, h_r = st.columns([3.8, 1.4])
                with h_l:
                    flag_txt = " · ★ MARCADA" if qid in st.session_state.flagged_ids else ""
                    st.markdown(
                        f'<div class="am-q-kicker">PREGUNTA {cur_idx + 1:02d} · OPCIÓN MÚLTIPLE · {html.escape(q["especialidad"].upper())}{flag_txt}</div>',
                        unsafe_allow_html=True,
                    )
                with h_r:
                    ask_hint = st.button("💡 Pedir pista al agente", key=f"hint_btn_{qid}_{cur_idx}", use_container_width=True)

                st.markdown(f'<div class="am-q-stem">{html.escape(q["enunciado"])}</div>', unsafe_allow_html=True)

                # Mostrar pista si se pidió
                if ask_hint:
                    if qid not in st.session_state.hints_cache:
                        ag = get_agent("deepseek-chat")
                        if ag:
                            with st.spinner("Generando pista socrática..."):
                                try:
                                    st.session_state.hints_cache[qid] = ag.get_socratic_hint(q)
                                except Exception as exc:
                                    st.error(str(exc))
                if qid in st.session_state.hints_cache:
                    st.markdown(
                        f'<div class="am-fb-hint"><strong>💡 Pista del agente:</strong> {html.escape(st.session_state.hints_cache[qid])}</div>',
                        unsafe_allow_html=True,
                    )

                # --- OPCIONES CLICKEABLES EN TARJETAS ---
                st.markdown('<div class="am-opt-zone">', unsafe_allow_html=True)
                clicked_opt = None
                for ltr, txt in sorted(q["opciones"].items()):
                    is_sel = selected_opt == ltr
                    if checked_state is not None and correct_key:
                        if ltr == correct_key and is_sel:
                            lbl = f"✔  {ltr}) {txt}   ·   ✓ Correcta"
                            btype = "primary"
                        elif ltr == correct_key:
                            lbl = f"✔  {ltr}) {txt}   ·   Clave correcta"
                            btype = "primary"
                        elif is_sel:
                            lbl = f"✖  {ltr}) {txt}   ·   Tu elección"
                            btype = "secondary"
                        else:
                            lbl = f"○  {ltr}) {txt}"
                            btype = "secondary"
                    else:
                        if is_sel:
                            lbl = f"◉  {ltr}) {txt}   ·   ✓ Seleccionado"
                            btype = "primary"
                        else:
                            lbl = f"○  {ltr}) {txt}"
                            btype = "secondary"

                    if st.button(lbl, key=f"opt_{qid}_{cur_idx}_{ltr}", type=btype, use_container_width=True):
                        clicked_opt = ltr
                st.markdown("</div>", unsafe_allow_html=True)

                # Al hacer clic en una opción
                if clicked_opt is not None:
                    st.session_state.exam_answers[qid] = clicked_opt
                    if is_tutor_mode:
                        # En Tutor Paso a paso: obtener contexto con IA si falta y evaluar al instante
                        if qid not in st.session_state.cache_sol and st.session_state.api_key.strip():
                            ag = get_agent()
                            if ag:
                                with st.spinner("agentemed está analizando tu respuesta y el contexto clínico..."):
                                    try:
                                        st.session_state.cache_sol[qid] = ag.solve_question(q)
                                        save_cache(CACHE_PATH, st.session_state.cache_sol)
                                    except Exception as exc:
                                        st.error(str(exc))
                        sol_now = st.session_state.cache_sol.get(qid)
                        ck_now = q.get("clave_oficial") or (sol_now.get("clave_correcta") if sol_now else None)
                        if ck_now:
                            was_checked = qid in st.session_state.exam_checked
                            is_ok = clicked_opt == ck_now
                            st.session_state.exam_checked[qid] = is_ok
                            if not was_checked:
                                record_mastery(qid, is_ok)
                    st.rerun()

                # Si está en Tutor Interactivo y ya seleccionó pero faltaba API key (sin clave oficial)
                if is_tutor_mode and selected_opt and checked_state is None and not correct_key:
                    st.info("Ingresa tu **DeepSeek API Key** en **⚙️ DeepSeek** (arriba a la derecha) para ver al instante si es correcta y su contexto clínico.")

                # --- CAJA DE FEEDBACK INLINE AI (VERDE / ROJA) COMO EN IMAGEN 1 ---
                if is_tutor_mode and checked_state is not None:
                    sol_show = st.session_state.cache_sol.get(qid)
                    ck_show = q.get("clave_oficial") or (sol_show.get("clave_correcta") if sol_show else "?")
                    ctx_txt = (
                        (sol_show.get("contexto_clinico") or sol_show.get("razonamiento_clinico") or "")
                        if sol_show
                        else f"Respuesta oficial confirmada: alternativa {ck_show} ({q['opciones'].get(ck_show, '')})."
                    )
                    ref_str = f"Ref: {q['examen']} · Pregunta #{q['numero']} (Pág. {q.get('pagina', '-')})"

                    if checked_state:
                        st.markdown(
                            f"""
                            <div class="am-fb-ok">
                                <div class="am-ai-circle am-ai-circle-ok">AI</div>
                                <div>
                                    <div class="am-fb-title-ok">¡Correcto!</div>
                                    <div class="am-fb-body">{html.escape(ctx_txt)}</div>
                                    <div class="am-fb-ref">{html.escape(ref_str)}</div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f"""
                            <div class="am-fb-err">
                                <div class="am-ai-circle am-ai-circle-err">AI</div>
                                <div>
                                    <div class="am-fb-title-err">Respuesta correcta: {ck_show}) {html.escape(q['opciones'].get(ck_show, ''))}</div>
                                    <div class="am-fb-body">{html.escape(ctx_txt)}</div>
                                    <div class="am-fb-ref">{html.escape(ref_str)}</div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    # Detalles adicionales desplegables (Descarte, Perla, Caso Gemelo)
                    if sol_show:
                        with st.expander("🔎 Ver descarte de todas las opciones y perla clave", expanded=False):
                            descarte = sol_show.get("descarte_opciones") or {}
                            for k_d in sorted(descarte.keys()):
                                icon = "🟢" if k_d == ck_show else "⚪"
                                st.markdown(f"- {icon} **{k_d})** {descarte[k_d]}")
                            perla = sol_show.get("perla_examen") or ""
                            if perla:
                                st.success(f"💎 **Perla clave:** {perla}")
                            bib = sol_show.get("bibliografia") or []
                            if bib:
                                st.caption("📚 " + " | ".join(bib))
                    else:
                        if st.button("🧠 Explicar contexto completo con DeepSeek", key=f"ctx_more_{qid}"):
                            ag = get_agent()
                            if ag:
                                with st.spinner("Generando contexto clínico..."):
                                    try:
                                        st.session_state.cache_sol[qid] = ag.solve_question(q)
                                        save_cache(CACHE_PATH, st.session_state.cache_sol)
                                        st.rerun()
                                    except Exception as exc:
                                        st.error(str(exc))

                    # Botón discreto de caso clínico gemelo
                    tw_c1, tw_c2 = st.columns([1.8, 3.2])
                    with tw_c1:
                        if st.button("🧬 Practicar caso gemelo", key=f"tw_btn_{qid}"):
                            ag = get_agent("deepseek-chat")
                            if ag:
                                with st.spinner("Creando caso gemelo inédito..."):
                                    try:
                                        st.session_state.twin_cache[qid] = ag.generate_twin_question(q)
                                    except Exception as exc:
                                        st.error(str(exc))
                    if qid in st.session_state.twin_cache:
                        tw = st.session_state.twin_cache[qid]
                        with st.expander("🧬 Caso Clínico Gemelo (Refuerzo Activo)", expanded=True):
                            st.write(tw.get("enunciado", ""))
                            t_opts = tw.get("opciones", {})
                            t_pick = st.radio(
                                "Elige tu respuesta:",
                                options=sorted(t_opts.keys()),
                                format_func=lambda k: f"{k}) {t_opts[k]}",
                                key=f"tw_rad_{qid}",
                            )
                            if st.button("Verificar caso gemelo", key=f"tw_chk_{qid}"):
                                tk = str(tw.get("clave_correcta", "")).strip().upper()[:1]
                                (st.success if t_pick == tk else st.error)(
                                    f"Clave: **{tk}** — {tw.get('contexto') or tw.get('explicacion', '')}"
                                )

            # --- 2. BARRA DE CONSULTA EN LÍNEA AL AGENTE (EXACTA A IMAGEN 1) ---
            st.write("")
            with st.container(border=True):
                with st.form(key=f"inline_ask_form_{qid}_{cur_idx}", clear_on_submit=True, border=False):
                    fc1, fc2 = st.columns([5.2, 1.1])
                    with fc1:
                        q_follow = st.text_input(
                            "Consulta al agente",
                            placeholder="Pregúntale al agente por qué la opción A no aplica aquí o pide más contexto...",
                            label_visibility="collapsed",
                        )
                    with fc2:
                        ask_sub = st.form_submit_button("Consultar", use_container_width=True)

                if ask_sub and q_follow.strip():
                    ag = get_agent()
                    if ag:
                        with st.spinner("Consultando a agentemed..."):
                            try:
                                ans_inline = ag.ask_about_question(q, st.session_state.cache_sol.get(qid), q_follow.strip())
                                st.session_state.inline_qa.setdefault(qid, []).append((q_follow.strip(), ans_inline))
                            except Exception as exc:
                                st.error(str(exc))

                for uq_i, ai_i in st.session_state.inline_qa.get(qid, [])[-3:]:
                    st.markdown(f"**Tú:** {uq_i}")
                    st.markdown(
                        f'<div class="am-fb-hint" style="border-style:solid;"><strong>🩺 agentemed:</strong><br>{ai_i}</div>',
                        unsafe_allow_html=True,
                    )

            # --- 3. BARRA INFERIOR DE NAVEGACIÓN (← Anterior | Marcar para revisar | Siguiente pregunta →) ---
            st.write("")
            nav1, nav_sp, nav2, nav3 = st.columns([1.3, 2.5, 1.7, 1.8])
            with nav1:
                if st.button("← Anterior", disabled=(cur_idx == 0), use_container_width=True, key="nav_prev"):
                    st.session_state.exam_idx = max(0, cur_idx - 1)
                    st.rerun()
            with nav2:
                is_flagged = qid in st.session_state.flagged_ids
                flag_lbl = "★ Marcada" if is_flagged else "Marcar para revisar"
                if st.button(flag_lbl, use_container_width=True, key="nav_flag"):
                    if is_flagged:
                        st.session_state.flagged_ids.discard(qid)
                    else:
                        st.session_state.flagged_ids.add(qid)
                    st.rerun()
            with nav3:
                if cur_idx + 1 < total_q:
                    if st.button("Siguiente pregunta →", type="primary", use_container_width=True, key="nav_next"):
                        st.session_state.exam_idx += 1
                        st.rerun()
                else:
                    if st.button("Finalizar y calificar →", type="primary", use_container_width=True, key="nav_finish"):
                        need_ai = [
                            item for item in qs
                            if not item.get("clave_oficial") and item["id"] not in st.session_state.cache_sol
                        ]
                        can_grade = True
                        if need_ai:
                            ag = get_agent("deepseek-chat")
                            if not ag:
                                can_grade = False
                            else:
                                with st.spinner(f"Calificando {len(need_ai)} preguntas con DeepSeek..."):
                                    try:
                                        st.session_state.cache_sol = ag.solve_batch_keys(need_ai, st.session_state.cache_sol, max_workers=5)
                                        save_cache(CACHE_PATH, st.session_state.cache_sol)
                                    except Exception as exc:
                                        st.error(str(exc))
                                        can_grade = False
                        if can_grade:
                            items_res = []
                            c_cnt = 0
                            for item in qs:
                                s_i = st.session_state.cache_sol.get(item["id"])
                                ck = item.get("clave_oficial") or (s_i.get("clave_correcta") if s_i else "?")
                                ua = st.session_state.exam_answers.get(item["id"], "—")
                                is_ok = ua == ck
                                if is_ok:
                                    c_cnt += 1
                                elif item["id"] not in st.session_state.wrong_ids:
                                    st.session_state.wrong_ids.append(item["id"])
                                if item["id"] not in st.session_state.exam_checked and ua != "—":
                                    record_mastery(item["id"], is_ok)
                                items_res.append(
                                    {
                                        "question": item,
                                        "solution": s_i,
                                        "user_answer": ua,
                                        "correct_key": ck,
                                        "is_correct": is_ok,
                                        "especialidad": (s_i.get("especialidad") if s_i else None) or item.get("especialidad", "Medicina"),
                                    }
                                )
                            pct = (c_cnt / max(1, total_q)) * 100.0
                            st.session_state.exam_result = {
                                "items": items_res,
                                "correct": c_cnt,
                                "total": total_q,
                                "pct": pct,
                                "elapsed_min": round((time.time() - st.session_state.exam_started_at) / 60.0, 1),
                            }
                            st.session_state.history_scores.append(
                                {"simulacro": len(st.session_state.history_scores) + 1, "puntaje_pct": round(pct, 1), "preguntas": total_q}
                            )
                            st.session_state.exam_finished = True
                            st.rerun()


# ===========================================================================
# VISTA 2: CHAT EN VIVO (EXACTA A IMAGEN 2 · ESTILO GEMINI/CHATGPT AZUL–VERDE)
# ===========================================================================
elif st.session_state.view == "chat":
    active_sid = st.session_state.active_session_id
    if active_sid not in st.session_state.chat_sessions:
        active_sid = next(iter(st.session_state.chat_sessions.keys()))
        st.session_state.active_session_id = active_sid
    session_obj = st.session_state.chat_sessions[active_sid]
    msgs: list[dict[str, Any]] = session_obj["messages"]

    # Top bar limpia igual a Imagen 2
    ct1, ct2, ct3, ct4 = st.columns([4.4, 1.45, 1.5, 1.15])
    with ct1:
        esp_sub = f" · {st.session_state.chat_filter_esp}" if st.session_state.chat_filter_esp != "Todas" else ""
        st.markdown(
            f"""
            <div class="am-topbar" style="margin-bottom:0.4rem;">
                <div>
                    <div class="am-topbar-title">
                        <span class="am-live-dot"></span>
                        <span>Tutor de Evaluación · Chat en Vivo</span>
                    </div>
                    <div class="am-topbar-sub">Basado en {len(exams_loaded)} exámenes ({len(bank_all):,} preguntas){html.escape(esp_sub)} · DeepSeek</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ct2:
        st.write("")
        if st.button("📝 Ver Vista Examen", use_container_width=True, key="chat_go_exam"):
            st.session_state.view = "exam"
            st.rerun()
    with ct3:
        st.write("")
        render_export_popover(st.session_state.exam_questions, msgs)
    with ct4:
        st.write("")
        render_settings_popover()

    # Columna centrada profesional para la conversación (como ChatGPT / Gemini / Imagen 2)
    _, chat_col, _ = st.columns([0.5, 9.0, 0.5])
    with chat_col:
        # Estado vacío: bienvenida elegante + tarjetas de inicio rápido
        if not msgs:
            st.markdown(
                """
                <div class="am-welcome">
                    <div class="am-welcome-icon">🩺</div>
                    <h2>¿Qué tema médico estudiamos hoy?</h2>
                    <p>Haz preguntas libres, pega casos clínicos o pide preguntas de ENAM / Residentado.
                    Te daré siempre la <strong>respuesta correcta</strong>, el <strong>contexto clínico</strong> y sus referencias del banco oficial.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")
            sc1, sc2 = st.columns(2)
            with sc1:
                if st.button("🩸 Anemia infantil (NTS MINSA) · Respuesta y contexto", use_container_width=True):
                    st.session_state.pending_chat_prompt = "Analiza las preguntas más importantes sobre anemia infantil según la norma técnica peruana del banco, con respuesta correcta y contexto clínico de cada una."
                    st.rerun()
                if st.button("🫀 Arritmias y EKG · Casos oficiales resueltos", use_container_width=True):
                    st.session_state.pending_chat_prompt = "Resuelve y explica el contexto clínico de los casos de fibrilación auricular y taquicardia supraventricular del banco."
                    st.rerun()
            with sc2:
                if st.button("🤰 Preeclampsia y Eclampsia · Criterios y manejo", use_container_width=True):
                    st.session_state.pending_chat_prompt = "Analiza los casos de preeclampsia severa, síndrome HELLP y eclampsia del banco. Dame la respuesta correcta y el contexto clínico de cada uno."
                    st.rerun()
                if st.button("🎯 Hazme una pregunta difícil para evaluarme ahora", use_container_width=True):
                    st.session_state.pending_chat_prompt = "Hazme una pregunta clínica retadora basada en el banco oficial (sin darme todavía la respuesta) y evalúa mi razonamiento paso a paso."
                    st.rerun()

        # Renderizado de mensajes (Usuario: burbuja derecha azul-verde | IA: avatar circular AI + tarjeta blanca con header)
        for m_idx, m in enumerate(msgs):
            if m["role"] == "user":
                safe_u = html.escape(m["content"]).replace("\n", "<br>")
                st.markdown(
                    f'<div class="am-user-row"><div class="am-user-bubble">{safe_u}</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                av_col, card_col = st.columns([0.55, 9.45])
                with av_col:
                    st.markdown('<div class="am-ai-circle" style="margin-top:8px;">AI</div>', unsafe_allow_html=True)
                with card_col:
                    with st.container(border=True):
                        sources = m.get("sources") or []
                        top_ref = (
                            f"Ref: {sources[0]['examen']} (#{sources[0]['numero']})"
                            if sources
                            else f"agentemed · {m.get('time', '')}"
                        )
                        st.markdown(
                            f"""
                            <div class="am-ai-card-hdr">
                                <span class="am-ai-tag">✓ Respuesta y Contexto</span>
                                <span class="am-ai-ref">{html.escape(top_ref)} · {m.get('time', '')}</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.markdown(m["content"])

                        if m.get("r1_thought"):
                            with st.expander("🔬 Ver cadena de razonamiento (DeepSeek-R1)"):
                                st.write(m["r1_thought"])

                        if sources:
                            with st.expander(f"📚 Fuentes oficiales del banco ({len(sources)} preguntas)"):
                                for s_i, s in enumerate(sources):
                                    st.markdown(
                                        f"**{s['examen']} · Pregunta #{s['numero']}** `{s['especialidad']}`"
                                    )
                                    st.write(s["enunciado"])
                                    st.markdown(
                                        "  \n".join(f"**{k})** {v}" for k, v in sorted(s.get("opciones", {}).items()))
                                    )
                                    if s.get("clave_oficial"):
                                        st.caption(f"🏛️ Clave oficial: **{s['clave_oficial']}**")
                                    if st.button("📝 Abrir en Vista Examen", key=f"open_ex_{m_idx}_{s_i}_{s['id']}"):
                                        st.session_state.exam_title = f"Caso del Chat · {s['especialidad']}"
                                        st.session_state.exam_questions = [s] + [x for x in sources if x["id"] != s["id"]]
                                        st.session_state.exam_idx = 0
                                        st.session_state.exam_answers = {}
                                        st.session_state.exam_checked = {}
                                        st.session_state.exam_finished = False
                                        st.session_state.view = "exam"
                                        st.rerun()
                                    st.divider()

        # Chips de acción rápida sobre el input (exactos a Imagen 2)
        st.write("")
        qp1, qp2, qp3 = st.columns(3)
        with qp1:
            if st.button("💡 Dame una pista", use_container_width=True, key="chip_hint"):
                st.session_state.pending_chat_prompt = "Dame una pista clínica breve sin revelar directamente la respuesta todavía."
                st.rerun()
        with qp2:
            if st.button("🩺 Explícalo con un ejemplo real", use_container_width=True, key="chip_ex"):
                st.session_state.pending_chat_prompt = "Explícame el concepto anterior con un caso clínico real paso a paso y su manejo práctico."
                st.rerun()
        with qp3:
            if st.button("🎯 Hazme una pregunta más difícil", use_container_width=True, key="chip_hard"):
                st.session_state.pending_chat_prompt = "Ahora formúlame una pregunta más difícil del banco oficial sobre este tema y luego dame su respuesta y contexto cuando te conteste."
                st.rerun()

    # Input inferior acoplado (estilo Gemini / ChatGPT)
    typed_prompt = st.chat_input("Escribe tu respuesta o haz una consulta sobre cualquier pregunta médica...")
    prompt_to_send = st.session_state.pending_chat_prompt or typed_prompt
    st.session_state.pending_chat_prompt = None

    if prompt_to_send:
        ag = get_agent()
        if ag:
            # Actualizar título de sesión automáticamente con el primer mensaje
            if not msgs:
                clean_title = re.sub(r"\s+", " ", prompt_to_send).strip()
                session_obj["title"] = (clean_title[:34] + "…") if len(clean_title) > 35 else clean_title

            rag = get_cached_rag(bank_all)
            retrieved = rag.search(
                prompt_to_send,
                top_k=5,
                specialty_filter=st.session_state.chat_filter_esp,
            )

            now_hhmm = datetime.now().strftime("%I:%M %p")
            msgs.append({"role": "user", "content": prompt_to_send, "time": now_hhmm})

            # Mostrar inmediatamente el mensaje del usuario y hacer streaming en vivo
            with chat_col:
                safe_u = html.escape(prompt_to_send).replace("\n", "<br>")
                st.markdown(
                    f'<div class="am-user-row"><div class="am-user-bubble">{safe_u}</div></div>',
                    unsafe_allow_html=True,
                )

                av_col, card_col = st.columns([0.55, 9.45])
                with av_col:
                    st.markdown('<div class="am-ai-circle" style="margin-top:8px;">AI</div>', unsafe_allow_html=True)
                with card_col:
                    with st.container(border=True):
                        top_ref = (
                            f"Ref: {retrieved[0]['examen']} (#{retrieved[0]['numero']})"
                            if retrieved
                            else "agentemed · DeepSeek IA"
                        )
                        st.markdown(
                            f"""
                            <div class="am-ai-card-hdr">
                                <span class="am-ai-tag">✓ Respuesta y Contexto</span>
                                <span class="am-ai-ref">{html.escape(top_ref)} · {now_hhmm}</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        thought_box = st.empty()
                        stream_box = st.empty()
                        acc_content = ""
                        acc_thought = ""
                        try:
                            for kind, piece in ag.stream_chat_qa_with_context(
                                prompt_to_send,
                                retrieved,
                                msgs[:-1],
                            ):
                                if kind == "reasoning":
                                    acc_thought += piece
                                    thought_box.caption("🔬 Razonando clínicamente (DeepSeek-R1)...")
                                else:
                                    acc_content += piece
                                    stream_box.markdown(acc_content + " ▌")
                            thought_box.empty()
                            stream_box.markdown(acc_content)
                            msgs.append(
                                {
                                    "role": "assistant",
                                    "content": acc_content,
                                    "sources": retrieved,
                                    "r1_thought": acc_thought or None,
                                    "time": datetime.now().strftime("%I:%M %p"),
                                }
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))


# ===========================================================================
# VISTA 3: BANCO, ANALÍTICA, CARGA MASIVA Y CLAVES OFICIALES
# ===========================================================================
else:
    st.markdown(
        """
        <div class="am-topbar">
            <div>
                <div class="am-topbar-title">📊 Banco Maestro, Analítica e Importación</div>
                <div class="am-topbar-sub">Gestiona tus 4,420 preguntas, agrega nuevos PDFs/ZIP o importa claves oficiales</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if bank_all:
        df = pd.DataFrame(
            [
                {
                    "Categoría": q.get("categoria", "Banco Médico"),
                    "Año": int(q.get("anio", 2025)),
                    "Examen": q["examen"],
                    "Especialidad": q.get("especialidad", "Medicina Interna"),
                    "Clave Oficial": "Sí" if q.get("clave_oficial") else "No",
                    "Caché IA": "Sí" if q["id"] in st.session_state.cache_sol else "No",
                }
                for q in bank_all
            ]
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Preguntas", f"{len(df):,}")
        k2.metric("Exámenes Únicos", df["Examen"].nunique())
        k3.metric("Claves Oficiales", int(df["Clave Oficial"].eq("Sí").sum()))
        k4.metric("Soluciones IA", int(df["Caché IA"].eq("Sí").sum()))

        g1, g2 = st.columns(2)
        with g1:
            esp_df = df["Especialidad"].value_counts().reset_index()
            esp_df.columns = ["Especialidad", "Preguntas"]
            fig1 = px.bar(
                esp_df,
                x="Preguntas",
                y="Especialidad",
                orientation="h",
                color="Preguntas",
                color_continuous_scale=["#BAE6FD", "#0284C7", "#0D9488", "#0B3D60"],
                title="Distribución por Especialidad",
            )
            fig1.update_layout(
                yaxis={"categoryorder": "total ascending"},
                coloraxis_showscale=False,
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig1, use_container_width=True)

        with g2:
            yr_df = df.groupby(["Año", "Categoría"]).size().reset_index(name="Preguntas")
            fig2 = px.bar(
                yr_df,
                x="Año",
                y="Preguntas",
                color="Categoría",
                barmode="stack",
                color_discrete_map={
                    "Residentado Médico (EXUN/CONAREME)": "#0B3D60",
                    "ENAM (ASPEFAM)": "#0D9488",
                    "Banco Médico": "#38BDF8",
                },
                title="Evolución Histórica (2015–2026)",
            )
            fig2.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
            st.plotly_chart(fig2, use_container_width=True)

    c_a1, c_a2 = st.columns(2)
    with c_a1:
        with st.container(border=True):
            st.markdown("#### 🏛️ Importar Claves Oficiales")
            if exams_loaded:
                tgt_ex = st.selectbox("Examen destino", exams_loaded, key="an_key_ex")
                raw_k = st.text_area("Pega claves (`1 A`, `2 D`...)", height=110, placeholder="1 A\n2 C\n3 D...")
                if st.button("Aplicar claves oficiales", type="primary"):
                    pairs = re.findall(r"(\d{1,3})\s*[:,\-\.\s]+\s*([A-Ea-e])\b", raw_k)
                    km = {int(n): l.upper() for n, l in pairs}
                    upd = 0
                    for q in st.session_state.bank:
                        if q["examen"] == tgt_ex and q["numero"] in km:
                            q["clave_oficial"] = km[q["numero"]]
                            upd += 1
                    if upd:
                        persist_bank_safe(st.session_state.bank, DATA_PATH)
                        st.success(f"✅ {upd} claves oficiales cargadas en {tgt_ex}.")
                    else:
                        st.warning("No se detectaron pares `número letra`.")

    with c_a2:
        with st.container(border=True):
            st.markdown("#### 📥 Exportar Banco Maestro")
            st.download_button(
                "📦 Descargar `banco_maestro.json` (4,420+ preg.)",
                data=json.dumps(st.session_state.bank, ensure_ascii=False, separators=(",", ":")),
                file_name="banco_maestro.json",
                mime="application/json",
                use_container_width=True,
            )
            st.download_button(
                "📊 Exportar Banco Completo a Excel (.xlsx)",
                data=export_bank_to_excel(st.session_state.bank, st.session_state.cache_sol),
                file_name="agentemed_banco_completo.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
