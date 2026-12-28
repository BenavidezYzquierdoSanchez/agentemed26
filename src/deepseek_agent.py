"""
Agente IA Médico de `agentemed` potenciado por DeepSeek API
(`deepseek-chat` V3 y `deepseek-reasoner` R1).

Capacidades:
1. Chat Clínico RAG: responde preguntas libres o pegadas entregando SIEMPRE
   la respuesta correcta y el contexto clínico completo de cada pregunta.
2. Resolución estructurada JSON para tutoría y calificación automática.
3. Pista Socrática Interactiva: orienta al estudiante sin revelar la clave.
4. Generador de Casos Clínicos Gemelos para aprendizaje activo.
5. Resolución en lote paralela para calificar exámenes formulados.
"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from openai import OpenAI


DEEPSEEK_BASE_URL = "https://api.deepseek.com"


SYSTEM_SOLVE_JSON_PROMPT = """Eres agentemed, un médico especialista peruano y docente principal de preparación para ENAM (ASPEFAM) y Residentado Médico (CONAREME / EXUN).
Priorizas:
- Normas Técnicas de Salud (NTS) y Guías de Práctica Clínica del MINSA / EsSalud (Perú) para salud pública, anemia, TB, VIH, dengue, inmunizaciones, obstetricia y pediatría.
- Bibliografía médica estándar (Harrison, Nelson, Williams, Sabiston, Schwartz, UpToDate) para clínica, cirugía y ciencias básicas.

Responde SIEMPRE en español y en formato JSON válido estrictamente con esta estructura:
{
  "clave_correcta": "A",
  "confianza": "Alta",
  "especialidad": "Medicina Interna",
  "tema_especifico": "Nombre preciso del tema médico",
  "datos_pivote": ["dato clínico clave 1", "dato clínico clave 2", "dato clínico clave 3"],
  "contexto_clinico": "Explicación clara, didáctica y profunda del contexto fisiopatológico, diagnóstico y terapéutico que fundamenta la respuesta correcta.",
  "descarte_opciones": {
    "A": "Por qué A es correcta o incorrecta",
    "B": "Por qué B es correcta o incorrecta",
    "C": "Por qué C es correcta o incorrecta",
    "D": "Por qué D es correcta o incorrecta"
  },
  "perla_examen": "Regla mnemotécnica o perla de alto rendimiento para no fallar nunca esta pregunta.",
  "bibliografia": ["Referencia 1 (ej. NTS MINSA / Harrison)", "Referencia 2"]
}
Incluye en "descarte_opciones" exactamente las letras presentes en la pregunta (A-D o A-E). NO escribas texto fuera del bloque JSON."""


def _extract_json_block(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(1)
    return json.loads(cleaned)


def format_question_prompt(q: dict[str, Any]) -> str:
    opts_lines = "\n".join(f"{k}. {v}" for k, v in sorted(q.get("opciones", {}).items()))
    oficial = f" | Clave oficial registrada: {q['clave_oficial']}" if q.get("clave_oficial") else ""
    return (
        f"Examen: {q.get('examen', 'Examen Médico')} ({q.get('anio', '')}) | Pregunta #{q.get('numero', '?')}{oficial}\n\n"
        f"ENUNCIADO:\n{q.get('enunciado', '')}\n\n"
        f"ALTERNATIVAS:\n{opts_lines}\n"
    )


class DeepSeekMedicalAgent:
    """Agente clínico multi-modo sobre la API oficial de DeepSeek."""

    def __init__(self, api_key: str, model: str = "deepseek-chat"):
        self.api_key = api_key.strip()
        self.model = model
        self.client = OpenAI(api_key=self.api_key, base_url=DEEPSEEK_BASE_URL)

    def test_connection(self) -> tuple[bool, str]:
        try:
            resp = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "user", "content": "Responde solo: OK"}],
                max_tokens=10,
                temperature=0,
            )
            txt = (resp.choices[0].message.content or "").strip()
            return True, f"Conexión exitosa con DeepSeek ({txt})"
        except Exception as exc:
            return False, self._friendly_error(exc)

    @staticmethod
    def _friendly_error(exc: Exception) -> str:
        msg = str(exc)
        if "401" in msg or "Authentication" in msg or "invalid" in msg.lower():
            return "API Key de DeepSeek inválida (Error 401). Verifica tu clave en platform.deepseek.com."
        if "402" in msg or "Insufficient Balance" in msg:
            return "Saldo insuficiente en tu cuenta DeepSeek (Error 402). Recarga créditos en platform.deepseek.com."
        if "429" in msg:
            return "Límite de peticiones alcanzado (Error 429). Espera unos segundos e intenta de nuevo."
        return f"Error al comunicarse con DeepSeek API: {msg}"

    def chat_qa_with_context(
        self,
        user_query: str,
        retrieved_questions: list[dict[str, Any]],
        history: list[dict[str, str]],
    ) -> tuple[str, str | None]:
        """
        Modo Chat principal de agentemed:
        Responde preguntas del usuario (temas, casos pegados o consultas sobre exámenes)
        entregando SIEMPRE la respuesta correcta y el contexto clínico detallado de cada pregunta.
        """
        ctx_blocks = []
        for idx, q in enumerate(retrieved_questions, 1):
            opts = "\n".join(f"  {k}. {v}" for k, v in sorted(q.get("opciones", {}).items()))
            key_str = f" | Clave oficial: {q['clave_oficial']}" if q.get("clave_oficial") else ""
            ctx_blocks.append(
                f"--- [Banco #{idx}] {q.get('examen')} · Pregunta #{q.get('numero')} "
                f"({q.get('especialidad')}, {q.get('anio')}){key_str} ---\n"
                f"{q.get('enunciado')}\n{opts}"
            )

        bank_ctx = (
            "\n\n".join(ctx_blocks)
            if ctx_blocks
            else "No hubo coincidencias exactas en el banco; responde usando tu conocimiento médico experto (MINSA Perú / Harrison / Nelson / Williams)."
        )

        sys_prompt = (
            "Eres **agentemed**, asistente médico experto en exámenes ENAM (ASPEFAM) y Residentado Médico (CONAREME / EXUN Perú).\n"
            "Tu misión en este chat es responder las preguntas del estudiante de forma didáctica, estructurada y precisa, "
            "utilizando las preguntas oficiales recuperadas del banco de 4,420 preguntas que se adjunta abajo.\n\n"
            "REGLAS DE RESPUESTA OBLIGATORIAS:\n"
            "1. Para CADA pregunta abordada (ya sea pegada por el usuario o recuperada del banco oficial), presenta siempre:\n"
            "   - **📌 Pregunta / Fuente:** Cita exacta del examen y número (ej. *CONAREME 2025 - Prueba A #14*) si proviene del banco.\n"
            "   - **✅ Respuesta Correcta:** Alternativa y respuesta directa.\n"
            "   - **🩺 Contexto Clínico y Fundamento:** Explicación clara de la fisiopatología, criterios diagnósticos, norma técnica MINSA Perú o guía vigente.\n"
            "   - **🔎 Por qué se descartan las demás opciones** (breve y directo cuando haya alternativas).\n"
            "   - **💎 Perla clave para el examen:** 1 frase memorable de alto rendimiento.\n"
            "2. Si el usuario hace una consulta temática amplia (ej. 'preguntas de preeclampsia' o 'manejo de anemia'), "
            "analiza los casos más representativos recuperados del banco dando respuesta + contexto de cada uno.\n"
            "3. Usa formato Markdown limpio con subtítulos claros y negritas moderadas. Responde siempre en español.\n\n"
            f"=== PREGUNTAS RECUPERADAS DEL BANCO OFICIAL ===\n{bank_ctx}"
        )

        messages = [{"role": "system", "content": sys_prompt}]
        for turn in history[-6:]:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": user_query})

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=2400,
                **({"temperature": 0.25} if self.model == "deepseek-chat" else {}),
            )
            msg = resp.choices[0].message
            return msg.content or "", getattr(msg, "reasoning_content", None)
        except Exception as exc:
            raise RuntimeError(self._friendly_error(exc)) from exc

    def solve_question(self, q: dict[str, Any], model_override: str | None = None) -> dict[str, Any]:
        """Resuelve una pregunta individual devolviendo JSON estructurado con clave y contexto clínico."""
        model_use = model_override or self.model
        kwargs: dict[str, Any] = {
            "model": model_use,
            "messages": [
                {"role": "system", "content": SYSTEM_SOLVE_JSON_PROMPT},
                {
                    "role": "user",
                    "content": format_question_prompt(q) + "\nAnaliza el caso clínico y devuelve ÚNICAMENTE el JSON solicitado.",
                },
            ],
            "max_tokens": 2200,
        }
        if model_use == "deepseek-chat":
            kwargs["temperature"] = 0.15
            kwargs["response_format"] = {"type": "json_object"}

        try:
            resp = self.client.chat.completions.create(**kwargs)
            msg = resp.choices[0].message
            content = msg.content or ""
            reasoning = getattr(msg, "reasoning_content", None)

            try:
                parsed = _extract_json_block(content)
            except Exception:
                clave_match = re.search(r'"?clave_correcta"?\s*[:=]\s*"?([A-E])"?', content)
                parsed = {
                    "clave_correcta": clave_match.group(1) if clave_match else "?",
                    "confianza": "Media",
                    "especialidad": q.get("especialidad", "Medicina Interna"),
                    "tema_especifico": "Análisis clínico",
                    "datos_pivote": [],
                    "contexto_clinico": content,
                    "descarte_opciones": {},
                    "perla_examen": "",
                    "bibliografia": [],
                }

            # Compatibilidad por si el modelo devuelve razonamiento_clinico
            if "contexto_clinico" not in parsed and "razonamiento_clinico" in parsed:
                parsed["contexto_clinico"] = parsed["razonamiento_clinico"]
            if "perla_examen" not in parsed and "perla_conareme" in parsed:
                parsed["perla_examen"] = parsed["perla_conareme"]

            parsed["clave_correcta"] = str(parsed.get("clave_correcta", "?")).strip().upper()[:1]
            parsed["modelo_usado"] = model_use
            if reasoning:
                parsed["cadena_razonamiento_r1"] = reasoning
            return parsed
        except Exception as exc:
            raise RuntimeError(self._friendly_error(exc)) from exc

    def get_socratic_hint(self, q: dict[str, Any]) -> str:
        """Entrega una pista clínica guiada SIN revelar la letra ni el texto exacto de la respuesta."""
        prompt = (
            "Da una PISTA CLÍNICA SOCRÁTICA breve (máximo 2-3 líneas) para ayudar al estudiante a razonar "
            "la siguiente pregunta médica.\n"
            "PROHIBIDO decir la letra correcta o nombrar directamente la alternativa ganadora. "
            "Señala solo los datos pivote clave y una pregunta guía.\n\n"
            f"{format_question_prompt(q)}"
        )
        try:
            resp = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": "Eres un tutor médico socrático de agentemed. Nunca reveles la respuesta en una pista."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.35,
                max_tokens=220,
            )
            return (resp.choices[0].message.content or "").strip()
        except Exception as exc:
            raise RuntimeError(self._friendly_error(exc)) from exc

    def generate_twin_question(self, q: dict[str, Any]) -> dict[str, Any]:
        """Genera un caso clínico gemelo inédito para consolidar el aprendizaje activo."""
        prompt = (
            "A partir de la siguiente pregunta oficial de medicina, crea UNA PREGUNTA GEMELA INÉDITA "
            "estilo ENAM/CONAREME (nuevo paciente, nuevos valores o giro clínico del mismo concepto clave) "
            "con 4 alternativas (A-D) y su solución con contexto.\n\n"
            f"{format_question_prompt(q)}\n\n"
            "Devuelve SOLO un JSON válido:\n"
            "{\n"
            '  "enunciado": "Caso clínico inédito...",\n'
            '  "opciones": {"A": "...", "B": "...", "C": "...", "D": "..."},\n'
            '  "clave_correcta": "B",\n'
            '  "contexto": "Explicación concisa de la respuesta y la relación con el caso original."\n'
            "}"
        )
        try:
            resp = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": "Eres redactor oficial de casos clínicos ENAM/CONAREME. Responde solo JSON válido."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.65,
                max_tokens=1100,
                response_format={"type": "json_object"},
            )
            return _extract_json_block(resp.choices[0].message.content or "{}")
        except Exception as exc:
            raise RuntimeError(self._friendly_error(exc)) from exc

    def solve_batch_keys(
        self,
        questions: list[dict[str, Any]],
        cache: dict[str, dict[str, Any]],
        max_workers: int = 5,
    ) -> dict[str, dict[str, Any]]:
        """Califica en paralelo las preguntas que aún no estén en caché."""
        pending = [q for q in questions if q["id"] not in cache]
        if not pending:
            return cache

        def _worker(q_item: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            res = self.solve_question(q_item, model_override="deepseek-chat")
            return q_item["id"], res

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_worker, q) for q in pending]
            for fut in as_completed(futures):
                qid, result = fut.result()
                cache[qid] = result
        return cache


def load_cache(path: str) -> dict[str, dict[str, Any]]:
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_cache(path: str, cache: dict[str, dict[str, Any]]) -> None:
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
    except Exception:
        pass
