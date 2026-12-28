"""
agentemed — Agente IA Minimalista e Interactivo para Exámenes de Medicina
(ENAM ASPEFAM + Residentado Médico CONAREME / EXUN · 4,420 preguntas reales)
Impulsado por DeepSeek API (deepseek-chat V3 / deepseek-reasoner R1).
"""

from __future__ import annotations

import json
import os
import random
import re
import time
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
# Configuración de página & Estética Minimalista Azul-Verde
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="agentemed",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

MINIMAL_BLUE_GREEN_CSS = """
<style>
    :root {
        --am-navy: #0B3D60;
        --am-blue: #0284C7;
        --am-teal: #0D9488;
        --am-green: #10B981;
        --am-bg: #F4F8FB;
        --am-surface: #FFFFFF;
        --am-border: #DCE8F0;
        --am-ink: #0F172A;
        --am-muted: #64748B;
    }

    .stApp {
        background-color: var(--am-bg);
    }

    /* Header minimalista */
    .am-header {
        background: linear-gradient(120deg, #0B3D60 0%, #0D6E8A 58%, #0D9488 100%);
        border-radius: 16px;
        padding: 1.15rem 1.6rem;
        margin-bottom: 1rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.8rem;
        box-shadow: 0 6px 20px rgba(11, 61, 96, 0.14);
    }
    .am-logo {
        font-size: 1.65rem;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: -0.6px;
        margin: 0;
        line-height: 1.1;
    }
    .am-logo span {
        color: #6EE7B7;
    }
    .am-sub {
        color: #E0F2FE;
        font-size: 0.88rem;
        margin: 0.2rem 0 0 0;
    }
    .am-pills {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
    }
    .am-pill {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #FFFFFF;
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        backdrop-filter: blur(4px);
    }

    /* Tarjeta de pregunta clínica */
    .am-card {
        background: var(--am-surface);
        border: 1px solid var(--am-border);
        border-left: 4px solid var(--am-teal);
        border-radius: 14px;
        padding: 1.25rem 1.45rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 2px 10px rgba(11, 61, 96, 0.04);
        color: var(--am-ink);
    }
    .am-card-meta {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-bottom: 0.65rem;
    }
    .am-tag-blue {
        background: #E0F2FE;
        color: #0B3D60;
        padding: 0.18rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
    }
    .am-tag-green {
        background: #D1FAE5;
        color: #065F46;
        padding: 0.18rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
    }
    .am-tag-muted {
        background: #F1F5F9;
        color: #475569;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .am-stem {
        font-size: 1.04rem;
        line-height: 1.58;
        color: #0F172A;
    }

    /* Bloques de contexto, pista y perla */
    .am-context-box {
        background: #F0F9FF;
        border: 1px solid #BAE6FD;
        border-left: 4px solid #0284C7;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.75rem 0;
        color: #0C4A6E;
        line-height: 1.55;
    }
    .am-pearl-box {
        background: #ECFDF5;
        border: 1px solid #A7F3D0;
        border-left: 4px solid #10B981;
        border-radius: 12px;
        padding: 0.9rem 1.15rem;
        margin: 0.75rem 0;
        color: #064E3B;
        line-height: 1.5;
    }
    .am-hint-box {
        background: #F0FDFA;
        border: 1px dashed #0D9488;
        border-radius: 12px;
        padding: 0.85rem 1.1rem;
        margin: 0.65rem 0;
        color: #134E4A;
    }

    /* Pestañas limpias azul-verde */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: #FFFFFF;
        padding: 5px;
        border-radius: 12px;
        border: 1px solid var(--am-border);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px;
        padding: 0.45rem 1rem;
        font-weight: 600;
        color: #334155;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(120deg, #0B3D60 0%, #0D9488 100%) !important;
        color: #FFFFFF !important;
    }

    /* Botones primarios azul-verde */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(120deg, #0B3D60 0%, #0D9488 100%);
        border: none;
        border-radius: 10px;
        font-weight: 600;
    }
    div.stButton > button {
        border-radius: 10px;
    }

    /* Sidebar minimalista */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid var(--am-border);
    }
</style>
"""
st.markdown(MINIMAL_BLUE_GREEN_CSS, unsafe_allow_html=True)

DATA_PATH = os.path.join("data", "banco_maestro.json")
PDF_FOLDER = os.path.join("data", "pdfs")
CACHE_PATH = os.path.join("data", "cache_respuestas.json")


# ---------------------------------------------------------------------------
# Carga y utilidades de estado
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


def init_state() -> None:
    if "bank" not in st.session_state:
        loaded_bank, reps = load_initial_bank(DATA_PATH, PDF_FOLDER)
        st.session_state.bank = loaded_bank
        st.session_state.last_ingest_report = reps
    if "cache_sol" not in st.session_state:
        st.session_state.cache_sol = load_cache(CACHE_PATH)
    if "api_key" not in st.session_state:
        st.session_state.api_key = get_secret_api_key()
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    if "hints_cache" not in st.session_state:
        st.session_state.hints_cache = {}
    if "twin_cache" not in st.session_state:
        st.session_state.twin_cache = {}
    if "wrong_ids" not in st.session_state:
        st.session_state.wrong_ids = []  # Cuaderno dinámico de errores
    if "xp_points" not in st.session_state:
        st.session_state.xp_points = 0
    if "streak" not in st.session_state:
        st.session_state.streak = 0
    if "best_streak" not in st.session_state:
        st.session_state.best_streak = 0
    # Estado del examen formulado
    if "exam_mode" not in st.session_state:
        st.session_state.exam_mode = "builder"  # builder | dynamic | timed | result | preview
    if "exam_title" not in st.session_state:
        st.session_state.exam_title = "Simulacro Personalizado agentemed"
    if "exam_questions" not in st.session_state:
        st.session_state.exam_questions = []
    if "exam_answers" not in st.session_state:
        st.session_state.exam_answers = {}
    if "exam_checked" not in st.session_state:
        st.session_state.exam_checked = {}  # qid -> bool (para práctica dinámica)
    if "exam_dyn_idx" not in st.session_state:
        st.session_state.exam_dyn_idx = 0
    if "exam_started_at" not in st.session_state:
        st.session_state.exam_started_at = 0.0
    if "exam_duration_min" not in st.session_state:
        st.session_state.exam_duration_min = 25
    if "exam_result" not in st.session_state:
        st.session_state.exam_result = None
    if "history_scores" not in st.session_state:
        st.session_state.history_scores = []
    if "trainer_cursor" not in st.session_state:
        st.session_state.trainer_cursor = 0
    if "trainer_target_id" not in st.session_state:
        st.session_state.trainer_target_id = None


init_state()


def get_agent(model_name: str) -> DeepSeekMedicalAgent | None:
    key = st.session_state.get("api_key", "").strip()
    if not key:
        st.warning("Ingresa tu **DeepSeek API Key** en el panel izquierdo para activar la IA de agentemed.")
        return None
    return DeepSeekMedicalAgent(api_key=key, model=model_name)


def register_answer_stats(qid: str, is_correct: bool) -> None:
    if is_correct:
        st.session_state.streak += 1
        st.session_state.best_streak = max(st.session_state.best_streak, st.session_state.streak)
        st.session_state.xp_points += 15 + min(15, st.session_state.streak * 2)
    else:
        st.session_state.streak = 0
        if qid not in st.session_state.wrong_ids:
            st.session_state.wrong_ids.append(qid)


def render_question_card(q: dict[str, Any], display_num: int | None = None) -> None:
    num_show = display_num if display_num is not None else q["numero"]
    img_tag = '<span class="am-tag-muted">🖼️ Refiere imagen</span>' if q.get("tiene_imagen") else ""
    key_tag = (
        f'<span class="am-tag-green">🏛️ Clave oficial disponible</span>'
        if q.get("clave_oficial")
        else ""
    )
    st.markdown(
        f"""
        <div class="am-card">
            <div class="am-card-meta">
                <span class="am-tag-blue">{q.get('examen', '')}</span>
                <span class="am-tag-green">{q.get('especialidad', 'Medicina Interna')}</span>
                <span class="am-tag-muted">Año {q.get('anio', '-')} · Pregunta #{q.get('numero', '-')}</span>
                {key_tag}{img_tag}
            </div>
            <div class="am-stem"><strong>{num_show}.</strong> {q.get('enunciado', '')}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_solution_context(
    q: dict[str, Any],
    sol: dict[str, Any] | None,
    user_choice: str | None = None,
) -> None:
    clave = q.get("clave_oficial") or (sol.get("clave_correcta") if sol else "?")
    conf = sol.get("confianza", "Alta") if sol else "Oficial"
    tema = sol.get("tema_especifico", "") if sol else ""
    opt_text = q.get("opciones", {}).get(clave, "")

    if user_choice and not user_choice.startswith("—"):
        if user_choice == clave:
            st.success(f"✅ **¡Correcto!** Clave **{clave}** — {opt_text}")
        else:
            st.error(f"❌ **Incorrecto.** Marcaste **{user_choice}** · Respuesta correcta: **{clave}** — {opt_text}")
    else:
        st.success(f"✅ **Respuesta Correcta: {clave}** — {opt_text} *(Confianza: {conf})*")

    if not sol:
        st.caption("Clave oficial cargada sin costo de API. Haz clic en **Explicar contexto con IA** si deseas el análisis fisiopatológico completo.")
        return

    if tema:
        st.markdown(f"**Tema clínico:** `{sol.get('especialidad') or q.get('especialidad')}` · **{tema}**")

    pivotes = sol.get("datos_pivote") or []
    if pivotes:
        st.markdown("**Datos pivote:** " + " · ".join(f"`{p}`" for p in pivotes))

    ctx = sol.get("contexto_clinico") or sol.get("razonamiento_clinico") or ""
    if ctx:
        st.markdown(
            f'<div class="am-context-box"><strong>🩺 Contexto Clínico y Fundamento:</strong><br>{ctx}</div>',
            unsafe_allow_html=True,
        )

    descarte = sol.get("descarte_opciones") or {}
    if descarte:
        with st.expander("🔍 Ver análisis y descarte de cada alternativa", expanded=True):
            for ltr in sorted(descarte.keys()):
                icon = "🟢" if ltr == clave else "⚪"
                st.markdown(f"- {icon} **{ltr}.** {descarte[ltr]}")

    perla = sol.get("perla_examen") or sol.get("perla_conareme") or ""
    if perla:
        st.markdown(
            f'<div class="am-pearl-box"><strong>💎 Perla clave para el examen:</strong><br>{perla}</div>',
            unsafe_allow_html=True,
        )

    biblio = sol.get("bibliografia") or []
    if biblio:
        st.caption("📚 Sustento: " + " | ".join(biblio))

    if sol.get("cadena_razonamiento_r1"):
        with st.expander("🔬 Cadena de razonamiento profundo (DeepSeek-R1)"):
            st.write(sol["cadena_razonamiento_r1"])


# ---------------------------------------------------------------------------
# Sidebar Minimalista — Configuración DeepSeek y Progreso del Estudiante
# ---------------------------------------------------------------------------
bank_all = st.session_state.bank
exams_loaded = sorted(list({q["examen"] for q in bank_all}))
categories_loaded = sorted(list({q.get("categoria", "Banco Médico") for q in bank_all}))
specialties_loaded = sorted(list({q.get("especialidad", "Medicina Interna") for q in bank_all}))
years_available = sorted(list({int(q.get("anio", 2025)) for q in bank_all})) if bank_all else [2025]
min_yr, max_yr = min(years_available), max(years_available)

with st.sidebar:
    st.markdown(
        "<div style='font-size:1.55rem;font-weight:800;color:#0B3D60;letter-spacing:-0.5px;'>"
        "agente<span style='color:#0D9488;'>med</span></div>"
        "<div style='font-size:0.8rem;color:#64748B;margin-bottom:0.8rem;'>"
        "IA Médica · ENAM & Residentado</div>",
        unsafe_allow_html=True,
    )

    api_input = st.text_input(
        "🔑 DeepSeek API Key",
        value=st.session_state.api_key,
        type="password",
        placeholder="sk-...",
        help="Consigue tu clave en platform.deepseek.com o configúrala en Streamlit Secrets como DEEPSEEK_API_KEY.",
    )
    if api_input != st.session_state.api_key:
        st.session_state.api_key = api_input.strip()

    model_option = st.selectbox(
        "🤖 Modelo DeepSeek",
        options=["deepseek-chat", "deepseek-reasoner"],
        index=0,
        format_func=lambda m: (
            "deepseek-chat (V3 · Rápido)"
            if m == "deepseek-chat"
            else "deepseek-reasoner (R1 · Razonamiento)"
        ),
    )

    c_api1, c_api2 = st.columns(2)
    with c_api1:
        if st.button("Probar API", use_container_width=True):
            ag = get_agent(model_option)
            if ag:
                with st.spinner("Conectando..."):
                    ok, msg = ag.test_connection()
                (st.success if ok else st.error)(msg)
    with c_api2:
        if st.button("Reset caché", use_container_width=True):
            st.session_state.cache_sol = {}
            save_cache(CACHE_PATH, {})
            st.info("Caché limpio.")

    st.divider()
    st.markdown("##### 🎯 Tu Progreso de Hoy")
    p_c1, p_c2 = st.columns(2)
    p_c1.metric("🔥 Racha", st.session_state.streak)
    p_c2.metric("⭐ XP", st.session_state.xp_points)
    p_c3, p_c4 = st.columns(2)
    p_c3.metric("🔁 Errores", len(st.session_state.wrong_ids))
    p_c4.metric("⚡ Caché IA", len(st.session_state.cache_sol))

    st.divider()
    st.caption(
        f"**Banco activo:** {len(bank_all):,} preguntas · {len(exams_loaded)} exámenes ({min_yr}–{max_yr})"
    )
    if st.session_state.cache_sol:
        st.download_button(
            "💾 Guardar caché IA (.json)",
            data=json.dumps(st.session_state.cache_sol, ensure_ascii=False, indent=2),
            file_name="agentemed_cache.json",
            mime="application/json",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Header Minimalista Azul-Verde
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="am-header">
        <div>
            <div class="am-logo">agente<span>med</span></div>
            <div class="am-sub">Chat clínico con respuesta y contexto · Formulador de exámenes · Aprendizaje activo con DeepSeek</div>
        </div>
        <div class="am-pills">
            <span class="am-pill">📚 {len(bank_all):,} preguntas</span>
            <span class="am-pill">📄 {len(exams_loaded)} exámenes ({min_yr}–{max_yr})</span>
            <span class="am-pill">🔥 Racha: {st.session_state.streak}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_chat, tab_exam, tab_trainer, tab_data = st.tabs(
    [
        "💬 Chat Clínico",
        "📝 Formular Examen",
        "🎯 Entrenador & Errores",
        "📊 Banco & Datos",
    ]
)


# ===========================================================================
# TAB 1: CHAT CLÍNICO (Preguntas + Respuesta + Contexto de cada pregunta)
# ===========================================================================
with tab_chat:
    # Filtros minimalistas en una fila compacta
    cf1, cf2, cf3, cf4 = st.columns([2, 2, 1.3, 1.1])
    with cf1:
        chat_cat = st.selectbox("Fuente del banco", ["Todas"] + categories_loaded, key="chat_cat")
    with cf2:
        chat_esp = st.selectbox("Especialidad", ["Todas"] + specialties_loaded, key="chat_esp")
    with cf3:
        chat_topk = st.slider("Preguntas de contexto", 2, 10, 5, key="chat_topk")
    with cf4:
        st.write("")
        if st.button("🗑️ Limpiar chat", use_container_width=True):
            st.session_state.chat_messages = []
            st.rerun()

    # Chips de inicio rápido cuando el chat está vacío
    quick_prompt = None
    if not st.session_state.chat_messages:
        st.markdown(
            "<div style='color:#475569;font-size:0.9rem;margin:0.3rem 0 0.6rem 0;'>"
            "Pregunta cualquier tema, pega una pregunta médica o pide analizar casos oficiales. "
            "<strong>agentemed</strong> te dará la <strong>respuesta correcta y el contexto clínico completo</strong> de cada pregunta.</div>",
            unsafe_allow_html=True,
        )
        q1, q2, q3, q4 = st.columns(4)
        if q1.button("🩸 Anemia infantil (NTS MINSA)", use_container_width=True):
            quick_prompt = "Dame las preguntas más importantes sobre anemia infantil y norma técnica peruana del banco, con su respuesta correcta y contexto clínico de cada una."
        if q2.button("🤰 Preeclampsia y Eclampsia", use_container_width=True):
            quick_prompt = "Analiza los casos de preeclampsia severa, síndrome HELLP y eclampsia presentes en el banco. Dame respuesta y contexto de cada pregunta."
        if q3.button("🫀 Arritmias y EKG", use_container_width=True):
            quick_prompt = "Resuelve y explica el contexto clínico de los casos de fibrilación auricular y taquicardia supraventricular del banco."
        if q4.button("👶 Distrés respiratorio RN", use_container_width=True):
            quick_prompt = "Compara los casos de dificultad respiratoria neonatal (membrana hialina, TTRN, SAM, hernia diafragmática) del banco con respuesta y contexto de cada uno."

    # Historial de mensajes
    for m_idx, msg in enumerate(st.session_state.chat_messages):
        with st.chat_message(msg["role"], avatar="🩺" if msg["role"] == "assistant" else "👤"):
            st.markdown(msg["content"])
            if msg.get("r1_thought"):
                with st.expander("🔬 Cadena de razonamiento interno (DeepSeek-R1)"):
                    st.write(msg["r1_thought"])
            sources = msg.get("sources") or []
            if sources:
                with st.expander(f"📚 Ver {len(sources)} preguntas oficiales recuperadas del banco", expanded=False):
                    for s_idx, s in enumerate(sources):
                        st.markdown(
                            f"**{s['examen']} · Pregunta #{s['numero']}** "
                            f"`{s['especialidad']}` · *Año {s.get('anio', '')}*"
                        )
                        st.write(s["enunciado"])
                        opts_inline = "  \n".join(f"**{k}.** {v}" for k, v in sorted(s.get("opciones", {}).items()))
                        st.markdown(opts_inline)
                        if s.get("clave_oficial"):
                            st.caption(f"🏛️ Clave oficial: **{s['clave_oficial']}**")
                        if st.button(
                            "🎯 Abrir en Entrenador",
                            key=f"jump_tr_{m_idx}_{s_idx}_{s['id']}",
                        ):
                            st.session_state.trainer_target_id = s["id"]
                            st.toast(f"Pregunta #{s['numero']} lista en la pestaña 'Entrenador & Errores'.")
                        st.divider()

    user_input = st.chat_input("Escribe tu pregunta, pega un caso clínico o busca un tema en las 4,420 preguntas...")
    final_prompt = quick_prompt or user_input

    if final_prompt:
        ag = get_agent(model_option)
        if ag:
            rag = get_cached_rag(bank_all)
            retrieved = rag.search(
                final_prompt,
                top_k=chat_topk,
                categoria_filter=chat_cat,
                specialty_filter=chat_esp,
            )

            st.session_state.chat_messages.append({"role": "user", "content": final_prompt})
            with st.chat_message("user", avatar="👤"):
                st.markdown(final_prompt)

            with st.chat_message("assistant", avatar="🩺"):
                with st.spinner("Consultando las 4,420 preguntas y redactando respuesta con contexto..."):
                    try:
                        reply_md, r1_thought = ag.chat_qa_with_context(
                            final_prompt,
                            retrieved,
                            st.session_state.chat_messages[:-1],
                        )
                        st.markdown(reply_md)
                        if r1_thought:
                            with st.expander("🔬 Cadena de razonamiento interno (DeepSeek-R1)"):
                                st.write(r1_thought)
                        if retrieved:
                            with st.expander(f"📚 Ver {len(retrieved)} preguntas oficiales recuperadas del banco", expanded=False):
                                for s in retrieved:
                                    st.markdown(f"**{s['examen']} · Pregunta #{s['numero']}** `{s['especialidad']}`")
                                    st.write(s["enunciado"])
                                    st.markdown(
                                        "  \n".join(f"**{k}.** {v}" for k, v in sorted(s.get("opciones", {}).items()))
                                    )
                                    st.divider()

                        st.session_state.chat_messages.append(
                            {
                                "role": "assistant",
                                "content": reply_md,
                                "sources": retrieved,
                                "r1_thought": r1_thought,
                            }
                        )
                    except Exception as exc:
                        st.error(str(exc))


# ===========================================================================
# TAB 2: FORMULAR EXAMEN (Constructor + Práctica Dinámica + Simulacro + Exportar)
# ===========================================================================
with tab_exam:
    if not bank_all:
        st.info("Carga exámenes en la pestaña **Banco & Datos** para formular exámenes.")

    # ----- MODO A: CONSTRUCTOR DE EXÁMENES -----
    elif st.session_state.exam_mode == "builder":
        st.markdown("#### ⚡ Plantillas rápidas de 1 clic")
        t1, t2, t3, t4 = st.columns(4)

        def _launch_template(title: str, subset: list[dict[str, Any]], count: int, mode: str) -> None:
            pool_copy = list(subset)
            random.shuffle(pool_copy)
            picked = pool_copy[:count]
            st.session_state.exam_title = title
            st.session_state.exam_questions = picked
            st.session_state.exam_answers = {}
            st.session_state.exam_checked = {}
            st.session_state.exam_dyn_idx = 0
            st.session_state.exam_started_at = time.time()
            st.session_state.exam_duration_min = max(10, int(len(picked) * 1.2))
            st.session_state.exam_result = None
            st.session_state.exam_mode = mode
            st.rerun()

        if t1.button("🩺 ENAM Express (15 preg.)", use_container_width=True):
            sub = [q for q in bank_all if "ENAM" in q.get("categoria", "")]
            _launch_template("ENAM Express — Práctica Dinámica", sub, 15, "dynamic")
        if t2.button("🏥 Residentado 2025 (20 preg.)", use_container_width=True):
            sub = [q for q in bank_all if "CONAREME 2025" in q.get("examen", "")]
            _launch_template("Residentado Médico 2025 — Práctica Dinámica", sub, 20, "dynamic")
        if t3.button("👶 Pediatría & Gineco (15 preg.)", use_container_width=True):
            sub = [q for q in bank_all if q.get("especialidad") in ("Pediatría y Neonatología", "Ginecología y Obstetricia")]
            _launch_template("Reto Pediatría & Gineco-Obstetricia", sub, 15, "dynamic")
        if t4.button("🏛️ Claves Oficiales $0 (20 preg.)", use_container_width=True):
            sub = [q for q in bank_all if q.get("clave_oficial")]
            if sub:
                _launch_template("Simulacro EXUN 2015 con Claves Oficiales", sub, 20, "dynamic")
            else:
                st.warning("No hay preguntas con clave oficial aún.")

        st.divider()
        st.markdown("#### 🛠️ Formula tu Examen Personalizado")

        f1, f2, f3 = st.columns([2.2, 1.5, 1.5])
        with f1:
            custom_title = st.text_input("Título del examen", value=st.session_state.exam_title)
        with f2:
            cat_sel = st.selectbox("Tipo de examen", ["Todas"] + categories_loaded, key="ex_cat")
        with f3:
            yr_sel = st.slider(
                "Rango de años",
                min_value=min_yr,
                max_value=max_yr,
                value=(min_yr, max_yr),
                key="ex_yrs",
            )

        f4, f5 = st.columns([2, 2])
        with f4:
            esp_multi = st.multiselect(
                "Especialidades (vacío = todas)",
                options=specialties_loaded,
                default=[],
                key="ex_esp_multi",
            )
        with f5:
            exams_for_cat = sorted(
                list(
                    {
                        q["examen"]
                        for q in bank_all
                        if (cat_sel == "Todas" or q.get("categoria") == cat_sel)
                        and yr_sel[0] <= int(q.get("anio", 2025)) <= yr_sel[1]
                    }
                )
            )
            exam_multi = st.multiselect(
                "Exámenes específicos (opcional)",
                options=exams_for_cat,
                default=[],
                key="ex_exam_multi",
            )

        f6, f7, f8, f9 = st.columns([2.2, 1, 1, 1.1])
        with f6:
            topic_kw = st.text_input(
                "Tema o palabra clave (opcional)",
                placeholder="Ej: dengue, preeclampsia, sepsis, tiroides, diabetes...",
                key="ex_topic_kw",
            )
        with f7:
            only_official = st.checkbox("Solo claves oficiales", value=False, key="ex_only_off")
        with f8:
            shuffle_opt = st.checkbox("Orden aleatorio", value=True, key="ex_shuffle")
        with f9:
            exclude_img = st.checkbox("Excluir ref. imagen", value=False, key="ex_no_img")

        # Filtrado en tiempo real
        pool = [
            q for q in bank_all
            if (cat_sel == "Todas" or q.get("categoria") == cat_sel)
            and (yr_sel[0] <= int(q.get("anio", 2025)) <= yr_sel[1])
            and (not esp_multi or q.get("especialidad") in esp_multi)
            and (not exam_multi or q.get("examen") in exam_multi)
            and (not only_official or bool(q.get("clave_oficial")))
            and (not exclude_img or not q.get("tiene_imagen"))
            and (
                not topic_kw.strip()
                or topic_kw.lower() in q["enunciado"].lower()
                or any(topic_kw.lower() in v.lower() for v in q["opciones"].values())
            )
        ]

        st.markdown(
            f"<div style='background:#ECFDF5;border:1px solid #A7F3D0;border-radius:10px;"
            f"padding:0.65rem 1rem;color:#065F46;font-weight:600;margin:0.5rem 0 0.8rem 0;'>"
            f"✅ Preguntas disponibles con tus filtros: <strong>{len(pool):,}</strong></div>",
            unsafe_allow_html=True,
        )

        if pool:
            s1, s2 = st.columns(2)
            with s1:
                n_pick = st.slider(
                    "Cantidad de preguntas del examen",
                    min_value=1,
                    max_value=min(100, len(pool)),
                    value=min(20, len(pool)),
                    key="ex_n_pick",
                )
            with s2:
                dur_min = st.slider(
                    "Tiempo para modo cronometrado (min)",
                    min_value=5,
                    max_value=180,
                    value=max(10, int(n_pick * 1.2)),
                    key="ex_dur",
                )

            def _prepare_exam(target_mode: str) -> None:
                selected = list(pool)
                if shuffle_opt:
                    random.shuffle(selected)
                st.session_state.exam_title = custom_title.strip() or "Examen Personalizado agentemed"
                st.session_state.exam_questions = selected[:n_pick]
                st.session_state.exam_answers = {}
                st.session_state.exam_checked = {}
                st.session_state.exam_dyn_idx = 0
                st.session_state.exam_started_at = time.time()
                st.session_state.exam_duration_min = int(dur_min)
                st.session_state.exam_result = None
                st.session_state.exam_mode = target_mode
                st.rerun()

            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("⚡ Practicar Modo Dinámico", type="primary", use_container_width=True):
                    _prepare_exam("dynamic")
            with b2:
                if st.button("⏱️ Rendir Simulacro Cronometrado", use_container_width=True):
                    _prepare_exam("timed")
            with b3:
                if st.button("🖨️ Ver y Exportar Examen Formulado", use_container_width=True):
                    _prepare_exam("preview")

    # ----- MODO B: PRÁCTICA DINÁMICA INTERACTIVA (Pregunta a pregunta con feedback, pista y gemelo) -----
    elif st.session_state.exam_mode == "dynamic":
        qs = st.session_state.exam_questions
        idx = st.session_state.exam_dyn_idx
        total = len(qs)
        q = qs[idx]
        qid = q["id"]

        top1, top2, top3, top4, top5 = st.columns([1.4, 1, 1, 1, 1.3])
        checked_cnt = len(st.session_state.exam_checked)
        correct_cnt = sum(1 for v in st.session_state.exam_checked.values() if v)
        top1.metric("Progreso", f"{idx + 1} / {total}")
        top2.metric("Aciertos", f"{correct_cnt}/{checked_cnt}" if checked_cnt else "0/0")
        top3.metric("🔥 Racha", st.session_state.streak)
        top4.metric("⭐ XP", st.session_state.xp_points)
        with top5:
            st.write("")
            if st.button("⬅️ Nuevo examen", use_container_width=True):
                st.session_state.exam_mode = "builder"
                st.rerun()

        st.progress((idx + 1) / max(1, total))
        render_question_card(q, display_num=idx + 1)

        opts = sorted(q["opciones"].keys())
        already_checked = qid in st.session_state.exam_checked
        prev_ans = st.session_state.exam_answers.get(qid)
        radio_idx = opts.index(prev_ans) if prev_ans in opts else None

        choice = st.radio(
            "Selecciona tu alternativa:",
            options=opts,
            index=radio_idx,
            format_func=lambda k: f"{k}. {q['opciones'][k]}",
            key=f"dyn_radio_{qid}_{idx}",
            disabled=already_checked,
        )

        act1, act2, act3, act4 = st.columns([2, 1.6, 1.6, 1.4])
        with act1:
            check_btn = st.button(
                "✅ Comprobar y Ver Contexto",
                type="primary",
                use_container_width=True,
                disabled=already_checked,
            )
        with act2:
            hint_btn = st.button("💡 Pedir Pista Socrática", use_container_width=True, disabled=already_checked)
        with act3:
            twin_btn = st.button("🧬 Caso Clínico Gemelo", use_container_width=True)
        with act4:
            if idx + 1 < total:
                if st.button("Siguiente ➡️", use_container_width=True):
                    st.session_state.exam_dyn_idx += 1
                    st.rerun()
            else:
                if st.button("🏆 Ver Resumen", use_container_width=True):
                    items = []
                    c_tot = 0
                    for item_q in qs:
                        sol_i = st.session_state.cache_sol.get(item_q["id"])
                        ck = item_q.get("clave_oficial") or (sol_i.get("clave_correcta") if sol_i else "?")
                        ua = st.session_state.exam_answers.get(item_q["id"], "—")
                        ok = ua == ck
                        if ok:
                            c_tot += 1
                        items.append(
                            {
                                "question": item_q,
                                "solution": sol_i,
                                "user_answer": ua,
                                "correct_key": ck,
                                "is_correct": ok,
                                "especialidad": (sol_i.get("especialidad") if sol_i else None) or item_q.get("especialidad", "Medicina"),
                            }
                        )
                    pct = (c_tot / max(1, total)) * 100.0
                    st.session_state.exam_result = {
                        "items": items,
                        "correct": c_tot,
                        "total": total,
                        "pct": pct,
                        "elapsed_min": round((time.time() - st.session_state.exam_started_at) / 60.0, 1),
                    }
                    st.session_state.history_scores.append(
                        {"simulacro": len(st.session_state.history_scores) + 1, "puntaje_pct": round(pct, 1), "preguntas": total}
                    )
                    st.session_state.exam_mode = "result"
                    st.rerun()

        if hint_btn:
            if qid not in st.session_state.hints_cache:
                ag = get_agent("deepseek-chat")
                if ag:
                    with st.spinner("Generando pista clínica sin revelar la respuesta..."):
                        try:
                            st.session_state.hints_cache[qid] = ag.get_socratic_hint(q)
                        except Exception as exc:
                            st.error(str(exc))

        if qid in st.session_state.hints_cache and not already_checked:
            st.markdown(
                f'<div class="am-hint-box"><strong>💡 Pista Socrática:</strong><br>{st.session_state.hints_cache[qid]}</div>',
                unsafe_allow_html=True,
            )

        if check_btn:
            if choice is None:
                st.warning("Marca una alternativa antes de comprobar.")
            else:
                st.session_state.exam_answers[qid] = choice
                # Si no hay solución cacheada y hay API Key, resolver para mostrar contexto completo
                if qid not in st.session_state.cache_sol:
                    if st.session_state.api_key:
                        ag = get_agent(model_option)
                        if ag:
                            with st.spinner("Analizando respuesta y contexto clínico con DeepSeek..."):
                                try:
                                    sol = ag.solve_question(q)
                                    st.session_state.cache_sol[qid] = sol
                                    save_cache(CACHE_PATH, st.session_state.cache_sol)
                                except Exception as exc:
                                    st.error(str(exc))
                    elif not q.get("clave_oficial"):
                        st.warning("Ingresa tu DeepSeek API Key para verificar esta pregunta (o usa exámenes con clave oficial).")

                sol_now = st.session_state.cache_sol.get(qid)
                correct_k = q.get("clave_oficial") or (sol_now.get("clave_correcta") if sol_now else None)
                if correct_k:
                    is_ok = choice == correct_k
                    st.session_state.exam_checked[qid] = is_ok
                    register_answer_stats(qid, is_ok)
                    st.rerun()

        if already_checked:
            sol_now = st.session_state.cache_sol.get(qid)
            render_solution_context(q, sol_now, st.session_state.exam_answers.get(qid))
            if not sol_now and st.button("🧠 Explicar contexto completo con DeepSeek", key=f"ctx_dyn_{qid}"):
                ag = get_agent(model_option)
                if ag:
                    with st.spinner("Generando contexto clínico..."):
                        try:
                            st.session_state.cache_sol[qid] = ag.solve_question(q)
                            save_cache(CACHE_PATH, st.session_state.cache_sol)
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))

        if twin_btn:
            ag = get_agent("deepseek-chat")
            if ag:
                with st.spinner("Creando caso clínico gemelo inédito..."):
                    try:
                        st.session_state.twin_cache[qid] = ag.generate_twin_question(q)
                    except Exception as exc:
                        st.error(str(exc))

        if qid in st.session_state.twin_cache:
            twin = st.session_state.twin_cache[qid]
            st.divider()
            st.markdown("#### 🧬 Caso Clínico Gemelo (Refuerzo Activo)")
            st.info(twin.get("enunciado", ""))
            t_opts = twin.get("opciones", {})
            t_pick = st.radio(
                "Responde el caso gemelo:",
                options=sorted(t_opts.keys()),
                format_func=lambda k: f"{k}. {t_opts[k]}",
                key=f"dyn_twin_{qid}",
            )
            if st.button("Verificar gemelo", key=f"dyn_twin_chk_{qid}"):
                tk = str(twin.get("clave_correcta", "")).strip().upper()[:1]
                if t_pick == tk:
                    st.success(f"✅ ¡Dominado! Respuesta: **{tk}**")
                else:
                    st.error(f"❌ Marcaste **{t_pick}**, la clave es **{tk}**")
                st.markdown(f"**Contexto:** {twin.get('contexto') or twin.get('explicacion', '')}")

    # ----- MODO C: SIMULACRO CRONOMETRADO -----
    elif st.session_state.exam_mode == "timed":
        qs = st.session_state.exam_questions
        elapsed = (time.time() - st.session_state.exam_started_at) / 60.0
        remaining = max(0.0, st.session_state.exam_duration_min - elapsed)
        answered = len(st.session_state.exam_answers)

        st.markdown(f"### ⏱️ {st.session_state.exam_title}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Respondidas", f"{answered} / {len(qs)}")
        m2.metric("Tiempo restante", f"{remaining:.1f} min")
        m3.progress(answered / max(1, len(qs)))

        for i, q in enumerate(qs, start=1):
            render_question_card(q, display_num=i)
            opts = sorted(q["opciones"].keys())
            cur_v = st.session_state.exam_answers.get(q["id"])
            val_i = (opts.index(cur_v) + 1) if cur_v in opts else 0
            pick = st.radio(
                f"Pregunta {i}",
                options=["— Sin responder —"] + opts,
                index=val_i,
                format_func=lambda k, o=q["opciones"]: k if k.startswith("—") else f"{k}. {o[k]}",
                key=f"timed_rad_{q['id']}_{i}",
                label_visibility="collapsed",
            )
            if not pick.startswith("—"):
                st.session_state.exam_answers[q["id"]] = pick
            elif q["id"] in st.session_state.exam_answers:
                del st.session_state.exam_answers[q["id"]]

        e1, e2 = st.columns([2, 1])
        with e1:
            grade_btn = st.button("✅ Finalizar y Calificar Examen", type="primary", use_container_width=True)
        with e2:
            if st.button("Cancelar", use_container_width=True):
                st.session_state.exam_mode = "builder"
                st.rerun()

        if grade_btn:
            need_ai = [
                q for q in qs
                if not q.get("clave_oficial") and q["id"] not in st.session_state.cache_sol
            ]
            ok_grade = True
            if need_ai:
                ag = get_agent("deepseek-chat")
                if not ag:
                    ok_grade = False
                else:
                    with st.spinner(f"Calificando {len(need_ai)} preguntas con DeepSeek API..."):
                        try:
                            st.session_state.cache_sol = ag.solve_batch_keys(need_ai, st.session_state.cache_sol, max_workers=5)
                            save_cache(CACHE_PATH, st.session_state.cache_sol)
                        except Exception as exc:
                            st.error(str(exc))
                            ok_grade = False

            if ok_grade:
                items = []
                c_cnt = 0
                for q in qs:
                    sol = st.session_state.cache_sol.get(q["id"])
                    ck = q.get("clave_oficial") or (sol.get("clave_correcta") if sol else "?")
                    ua = st.session_state.exam_answers.get(q["id"], "—")
                    is_ok = ua == ck
                    if is_ok:
                        c_cnt += 1
                    else:
                        if q["id"] not in st.session_state.wrong_ids:
                            st.session_state.wrong_ids.append(q["id"])
                    items.append(
                        {
                            "question": q,
                            "solution": sol,
                            "user_answer": ua,
                            "correct_key": ck,
                            "is_correct": is_ok,
                            "especialidad": (sol.get("especialidad") if sol else None) or q.get("especialidad", "Medicina"),
                        }
                    )
                pct = (c_cnt / max(1, len(qs))) * 100.0
                st.session_state.xp_points += c_cnt * 12
                st.session_state.exam_result = {
                    "items": items,
                    "correct": c_cnt,
                    "total": len(qs),
                    "pct": pct,
                    "elapsed_min": round(elapsed, 1),
                }
                st.session_state.history_scores.append(
                    {"simulacro": len(st.session_state.history_scores) + 1, "puntaje_pct": round(pct, 1), "preguntas": len(qs)}
                )
                st.session_state.exam_mode = "result"
                st.rerun()

    # ----- MODO D: VISTA PREVIA & EXPORTACIÓN DEL EXAMEN FORMULADO -----
    elif st.session_state.exam_mode == "preview":
        qs = st.session_state.exam_questions
        title = st.session_state.exam_title
        st.markdown(f"### 🖨️ Examen Formulado: {title} ({len(qs)} preguntas)")

        p1, p2, p3, p4 = st.columns(4)
        with p1:
            html_blank = export_exam_html(title, qs, st.session_state.cache_sol, include_solutions=False)
            st.download_button(
                "📄 Examen Sin Claves (.html)",
                data=html_blank,
                file_name="agentemed_examen.html",
                mime="text/html",
                use_container_width=True,
            )
        with p2:
            html_sol = export_exam_html(title, qs, st.session_state.cache_sol, include_solutions=True)
            st.download_button(
                "✅ Solucionario + Contexto (.html)",
                data=html_sol,
                file_name="agentemed_solucionario.html",
                mime="text/html",
                use_container_width=True,
            )
        with p3:
            xlsx_ex = export_bank_to_excel(qs, st.session_state.cache_sol)
            st.download_button(
                "📊 Exportar a Excel (.xlsx)",
                data=xlsx_ex,
                file_name="agentemed_examen.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        with p4:
            if st.button("⬅️ Volver al constructor", use_container_width=True):
                st.session_state.exam_mode = "builder"
                st.rerun()

        # Botón para generar soluciones con DeepSeek antes de exportar el solucionario
        missing_sol = [q for q in qs if q["id"] not in st.session_state.cache_sol]
        c_act1, c_act2 = st.columns([2, 1])
        with c_act1:
            if missing_sol:
                if st.button(
                    f"🧠 Generar claves y contexto IA para las {len(missing_sol)} preguntas pendientes",
                    type="primary",
                    use_container_width=True,
                ):
                    ag = get_agent("deepseek-chat")
                    if ag:
                        with st.spinner(f"Resolviendo {len(missing_sol)} preguntas en paralelo con DeepSeek..."):
                            try:
                                st.session_state.cache_sol = ag.solve_batch_keys(missing_sol, st.session_state.cache_sol, max_workers=5)
                                save_cache(CACHE_PATH, st.session_state.cache_sol)
                                st.success("¡Solucionario completo listo para descargar!")
                                st.rerun()
                            except Exception as exc:
                                st.error(str(exc))
            else:
                st.success("✅ Todas las preguntas de este examen ya tienen clave y contexto clínico listos.")
        with c_act2:
            if st.button("⚡ Practicar este examen ahora", use_container_width=True):
                st.session_state.exam_mode = "dynamic"
                st.rerun()

        st.caption("Consejo: abre el archivo `.html` descargado en tu navegador y presiona `Ctrl + P` → **Guardar como PDF** para imprimir un cuadernillo impecable.")
        for i, q in enumerate(qs[:15], 1):
            with st.expander(f"{i}. [{q['examen']} #{q['numero']}] {q['enunciado'][:95]}..."):
                st.write(q["enunciado"])
                for k, v in sorted(q["opciones"].items()):
                    st.markdown(f"- **{k}.** {v}")
                if q["id"] in st.session_state.cache_sol:
                    render_solution_context(q, st.session_state.cache_sol[q["id"]])
        if len(qs) > 15:
            st.caption(f"Mostrando vista previa de 15 de {len(qs)} preguntas (todas se incluyen en la descarga).")

    # ----- MODO E: RESULTADOS DEL EXAMEN -----
    else:
        res = st.session_state.exam_result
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
        fig_r.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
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
            if st.button("🔁 Formular Nuevo Examen", type="primary", use_container_width=True):
                st.session_state.exam_mode = "builder"
                st.session_state.exam_result = None
                st.rerun()

        only_err = st.checkbox("Ver solo preguntas incorrectas", value=False)
        for i, it in enumerate(res["items"], 1):
            if only_err and it["is_correct"]:
                continue
            q = it["question"]
            icon = "✅" if it["is_correct"] else "❌"
            with st.expander(
                f"{icon} {i}. {q['examen']} #{q['numero']} | Tu respuesta: {it['user_answer']} | Clave: {it['correct_key']}",
                expanded=not it["is_correct"],
            ):
                st.write(q["enunciado"])
                for k, v in sorted(q["opciones"].items()):
                    st.markdown(f"- **{k}.** {v}")
                render_solution_context(q, it["solution"], it["user_answer"])


# ===========================================================================
# TAB 3: ENTRENADOR ACTIVO & CUADERNO DE ERRORES
# ===========================================================================
with tab_trainer:
    mode_tr = st.radio(
        "Modo de estudio:",
        options=["📚 Explorar todo el banco (4,420)", f"🔁 Repasar mis errores ({len(st.session_state.wrong_ids)})"],
        horizontal=True,
        key="tr_mode_radio",
    )

    if mode_tr.startswith("🔁"):
        wrong_set = set(st.session_state.wrong_ids)
        filtered_tr = [q for q in bank_all if q["id"] in wrong_set]
        if not filtered_tr:
            st.success("🎉 ¡No tienes preguntas pendientes en tu Cuaderno de Errores! Practica un examen o explora el banco completo.")
    else:
        tr1, tr2, tr3, tr4 = st.columns([1.6, 1.8, 1.5, 1.8])
        with tr1:
            tr_cat = st.selectbox("Categoría", ["Todas"] + categories_loaded, key="tr_cat")
        with tr2:
            tr_ex_opts = sorted(
                list({q["examen"] for q in bank_all if tr_cat == "Todas" or q.get("categoria") == tr_cat})
            )
            tr_exam = st.selectbox("Examen", ["Todos"] + tr_ex_opts, key="tr_exam")
        with tr3:
            tr_esp = st.selectbox("Especialidad", ["Todas"] + specialties_loaded, key="tr_esp")
        with tr4:
            tr_kw = st.text_input("Buscar caso o palabra", placeholder="Ej: dengue, EKG, apnea...", key="tr_kw")

        filtered_tr = [
            q for q in bank_all
            if (tr_cat == "Todas" or q.get("categoria") == tr_cat)
            and (tr_exam == "Todos" or q["examen"] == tr_exam)
            and (tr_esp == "Todas" or q.get("especialidad") == tr_esp)
            and (
                not tr_kw.strip()
                or tr_kw.lower() in q["enunciado"].lower()
                or any(tr_kw.lower() in v.lower() for v in q["opciones"].values())
            )
        ]

    # Si el usuario saltó desde el chat hacia una pregunta específica
    if st.session_state.trainer_target_id and filtered_tr:
        for i_f, q_f in enumerate(filtered_tr):
            if q_f["id"] == st.session_state.trainer_target_id:
                st.session_state.trainer_cursor = i_f
                break
        st.session_state.trainer_target_id = None

    if filtered_tr:
        if st.session_state.trainer_cursor >= len(filtered_tr):
            st.session_state.trainer_cursor = 0

        n1, n2, n3, n4 = st.columns([1, 4.2, 1, 1])
        with n1:
            if st.button("⬅️ Ant.", key="tr_prev", use_container_width=True):
                st.session_state.trainer_cursor = (st.session_state.trainer_cursor - 1) % len(filtered_tr)
                st.rerun()
        with n2:
            sel_i = st.selectbox(
                f"Pregunta ({len(filtered_tr):,} disponibles)",
                range(len(filtered_tr)),
                index=st.session_state.trainer_cursor,
                format_func=lambda i: f"#{filtered_tr[i]['numero']} · {filtered_tr[i]['examen'][:28]} — {filtered_tr[i]['enunciado'][:55]}...",
                label_visibility="collapsed",
                key="tr_sel_q",
            )
            st.session_state.trainer_cursor = sel_i
        with n3:
            if st.button("Sig. ➡️", key="tr_next", use_container_width=True):
                st.session_state.trainer_cursor = (st.session_state.trainer_cursor + 1) % len(filtered_tr)
                st.rerun()
        with n4:
            if st.button("🎲 Azar", key="tr_rand", use_container_width=True):
                st.session_state.trainer_cursor = random.randrange(len(filtered_tr))
                st.rerun()

        q_tr = filtered_tr[st.session_state.trainer_cursor]
        qid_tr = q_tr["id"]
        render_question_card(q_tr)

        opts_tr = sorted(q_tr["opciones"].keys())
        pick_tr = st.radio(
            "Prueba tu respuesta (opcional):",
            options=["— Solo ver análisis —"] + opts_tr,
            format_func=lambda k: k if k.startswith("—") else f"{k}. {q_tr['opciones'][k]}",
            key=f"tr_rad_{qid_tr}",
        )
        chosen_tr = None if pick_tr.startswith("—") else pick_tr

        tb1, tb2, tb3, tb4 = st.columns([2, 1.5, 1.5, 1.3])
        with tb1:
            btn_sol = st.button("🧠 Respuesta y Contexto IA", type="primary", use_container_width=True)
        with tb2:
            btn_hint = st.button("💡 Pista Socrática", key=f"tr_h_{qid_tr}", use_container_width=True)
        with tb3:
            btn_twin = st.button("🧬 Caso Gemelo", key=f"tr_t_{qid_tr}", use_container_width=True)
        with tb4:
            if qid_tr in st.session_state.wrong_ids:
                if st.button("✅ Dominada", use_container_width=True):
                    st.session_state.wrong_ids.remove(qid_tr)
                    st.toast("Eliminada del Cuaderno de Errores.")
                    st.rerun()
            else:
                if st.button("📌 Guardar fallo", use_container_width=True):
                    st.session_state.wrong_ids.append(qid_tr)
                    st.toast("Agregada al Cuaderno de Errores.")
                    st.rerun()

        if btn_hint:
            if qid_tr not in st.session_state.hints_cache:
                ag = get_agent("deepseek-chat")
                if ag:
                    with st.spinner("Generando pista..."):
                        try:
                            st.session_state.hints_cache[qid_tr] = ag.get_socratic_hint(q_tr)
                        except Exception as exc:
                            st.error(str(exc))

        if qid_tr in st.session_state.hints_cache:
            st.markdown(
                f'<div class="am-hint-box"><strong>💡 Pista Socrática:</strong><br>{st.session_state.hints_cache[qid_tr]}</div>',
                unsafe_allow_html=True,
            )

        if btn_sol:
            if qid_tr not in st.session_state.cache_sol:
                ag = get_agent(model_option)
                if ag:
                    with st.spinner(f"Analizando con DeepSeek ({model_option})..."):
                        try:
                            st.session_state.cache_sol[qid_tr] = ag.solve_question(q_tr)
                            save_cache(CACHE_PATH, st.session_state.cache_sol)
                        except Exception as exc:
                            st.error(str(exc))

        if qid_tr in st.session_state.cache_sol:
            render_solution_context(q_tr, st.session_state.cache_sol[qid_tr], chosen_tr)
        elif q_tr.get("clave_oficial") and chosen_tr:
            render_solution_context(q_tr, None, chosen_tr)

        if btn_twin:
            ag = get_agent("deepseek-chat")
            if ag:
                with st.spinner("Generando caso clínico gemelo..."):
                    try:
                        st.session_state.twin_cache[qid_tr] = ag.generate_twin_question(q_tr)
                    except Exception as exc:
                        st.error(str(exc))

        if qid_tr in st.session_state.twin_cache:
            tw = st.session_state.twin_cache[qid_tr]
            st.divider()
            st.markdown("#### 🧬 Caso Clínico Gemelo")
            st.info(tw.get("enunciado", ""))
            t_opts = tw.get("opciones", {})
            t_p = st.radio(
                "Tu respuesta al gemelo:",
                options=sorted(t_opts.keys()),
                format_func=lambda k: f"{k}. {t_opts[k]}",
                key=f"tr_tw_r_{qid_tr}",
            )
            if st.button("Comprobar gemelo", key=f"tr_tw_c_{qid_tr}"):
                tk = str(tw.get("clave_correcta", "")).strip().upper()[:1]
                (st.success if t_p == tk else st.error)(
                    f"Clave correcta: **{tk}** · {tw.get('contexto') or tw.get('explicacion', '')}"
                )


# ===========================================================================
# TAB 4: BANCO & DATOS (Analítica Azul-Verde + Carga Masiva + Claves)
# ===========================================================================
with tab_data:
    if bank_all:
        df = pd.DataFrame(
            [
                {
                    "Categoría": q.get("categoria", "Banco Médico"),
                    "Año": int(q.get("anio", 2025)),
                    "Examen": q["examen"],
                    "Especialidad": q.get("especialidad", "Medicina Interna"),
                    "Clave Oficial": "Sí" if q.get("clave_oficial") else "No",
                    "Resuelta IA": "Sí" if q["id"] in st.session_state.cache_sol else "No",
                }
                for q in bank_all
            ]
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Preguntas", f"{len(df):,}")
        k2.metric("Exámenes Únicos", df["Examen"].nunique())
        k3.metric("Claves Oficiales", int(df["Clave Oficial"].eq("Sí").sum()))
        k4.metric("Caché IA", int(df["Resuelta IA"].eq("Sí").sum()))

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
                title="Evolución Histórica del Banco (2015–2026)",
            )
            fig2.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
            st.plotly_chart(fig2, use_container_width=True)

        if st.session_state.history_scores:
            df_h = pd.DataFrame(st.session_state.history_scores)
            fig_h = px.line(
                df_h,
                x="simulacro",
                y="puntaje_pct",
                markers=True,
                title="Evolución de tus Simulacros (%)",
                color_discrete_sequence=["#0D9488"],
            )
            fig_h.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
            st.plotly_chart(fig_h, use_container_width=True)

    st.divider()
    st.markdown("#### 📂 Agregar más Exámenes en PDF o `.zip`")
    up_files = st.file_uploader(
        "Arrastra nuevos PDFs, un .ZIP con exámenes o un `banco_maestro.json` (hasta 200 MB)",
        type=["pdf", "zip", "json"],
        accept_multiple_files=True,
    )
    if up_files and st.button(f"⚙️ Procesar {len(up_files)} archivo(s)", type="primary"):
        prog = st.progress(0.0, text="Procesando archivos...")
        reps = []
        by_id = {q["id"]: q for q in st.session_state.bank}
        added = 0
        for i_u, uf in enumerate(up_files):
            prog.progress(i_u / len(up_files), text=f"Leyendo {uf.name}...")
            raw = uf.read()
            if uf.name.lower().endswith(".pdf"):
                pqs, rep = parse_medical_exam_pdf_with_report(raw, exam_name=uf.name.rsplit(".", 1)[0])
                reps.append(rep)
            elif uf.name.lower().endswith(".zip"):
                pqs, zreps = parse_zip_of_pdfs(raw)
                reps.extend(zreps)
            elif uf.name.lower().endswith(".json"):
                loaded = json.loads(raw.decode("utf-8"))
                pqs = loaded if isinstance(loaded, list) else []
                reps.append({"archivo": uf.name, "paginas": "-", "preguntas": len(pqs), "claves": 0, "incompletas": 0, "estado": "OK (JSON)", "nota": "Importado."})
            else:
                pqs = []
            for q in pqs:
                if q.get("id") and q["id"] not in by_id:
                    by_id[q["id"]] = q
                    added += 1
        prog.progress(1.0, text="Listo")
        st.session_state.bank = list(by_id.values())
        st.session_state.last_ingest_report = reps
        persist_bank_safe(st.session_state.bank, DATA_PATH)
        st.success(f"✅ +{added} preguntas nuevas agregadas (Total: {len(st.session_state.bank):,}).")

    if st.session_state.get("last_ingest_report"):
        st.dataframe(pd.DataFrame(st.session_state.last_ingest_report), use_container_width=True, hide_index=True)

    st.divider()
    c_k1, c_k2 = st.columns(2)
    with c_k1:
        st.markdown("#### 🏛️ Importar Claves Oficiales")
        if exams_loaded:
            tgt_ex = st.selectbox("Examen destino", exams_loaded, key="imp_key_ex")
            raw_k = st.text_area("Pega claves (`1 A`, `2 D`...)", height=100, placeholder="1 A\n2 C\n3 D...")
            if st.button("Aplicar claves oficiales"):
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

    with c_k2:
        st.markdown("#### 📥 Exportar Banco Completo")
        st.download_button(
            "📦 Descargar `banco_maestro.json` (4,420+ preg.)",
            data=json.dumps(st.session_state.bank, ensure_ascii=False, separators=(",", ":")),
            file_name="banco_maestro.json",
            mime="application/json",
            use_container_width=True,
        )
        st.download_button(
            "📊 Exportar Banco a Excel (.xlsx)",
            data=export_bank_to_excel(st.session_state.bank, st.session_state.cache_sol),
            file_name="agentemed_banco_completo.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
