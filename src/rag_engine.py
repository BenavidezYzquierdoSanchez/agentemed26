"""
Motor RAG rápido para agentemed (4,420+ preguntas CONAREME / EXUN / ENAM).
Combina:
1. Detección directa de referencias exactas (ej. "CONAREME 2025 Prueba A pregunta 15" o "ENAM 2026 #3").
2. Similitud semántica TF-IDF (unigramas y bigramas médicos normalizados en español).
3. Filtros por categoría, rango de años, examen y especialidad.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


SPANISH_STOPWORDS = [
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por",
    "un", "para", "con", "no", "una", "su", "al", "lo", "como", "mas", "pero",
    "sus", "le", "ya", "o", "este", "si", "porque", "esta", "entre", "cuando",
    "muy", "sin", "sobre", "tambien", "me", "hasta", "hay", "donde", "quien",
    "desde", "todo", "nos", "durante", "todos", "uno", "les", "ni", "contra",
    "otros", "ese", "eso", "ante", "ellos", "e", "esto", "mi", "antes",
    "algunos", "unos", "yo", "otro", "otras", "otra", "tanto", "esa", "estos",
    "mucho", "quienes", "nada", "muchos", "cual", "poco", "ella", "estar",
    "estas", "algunas", "algo", "nosotros", "es", "son", "fue", "han", "ser",
    "tiene", "hace", "presenta", "acude", "examen", "dame", "dime", "explica",
    "explicame", "preguntas", "pregunta", "respuesta", "contexto",
]


def normalize_text(text: str) -> str:
    text = text.lower()
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-z0-9\s/+-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def bank_signature(questions: list[dict[str, Any]]) -> str:
    h = hashlib.md5()
    h.update(str(len(questions)).encode("utf-8"))
    for q in questions:
        h.update(q.get("id", "").encode("utf-8"))
    return h.hexdigest()


class MedicalExamRAG:
    """Índice de recuperación rápida sobre el banco completo de agentemed."""

    def __init__(self, questions: list[dict[str, Any]]):
        self.questions = questions
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words=SPANISH_STOPWORDS,
            sublinear_tf=True,
            max_features=35000,
        )
        self.docs = [self._question_to_doc(q) for q in questions]
        self.matrix = self.vectorizer.fit_transform(self.docs) if self.docs else None

    @staticmethod
    def _question_to_doc(q: dict[str, Any]) -> str:
        opts = " ".join(f"{k} {v}" for k, v in q.get("opciones", {}).items())
        raw = (
            f"{q.get('categoria', '')} {q.get('anio', '')} {q.get('examen', '')} "
            f"{q.get('especialidad', '')} {q.get('enunciado', '')} {opts}"
        )
        return normalize_text(raw)

    def _exact_ref_matches(self, query: str, pool_indices: list[int]) -> list[int]:
        """Si el usuario pide un año y número de pregunta (ej. 'CONAREME 2025 Prueba A #15'), prioriza esa coincidencia."""
        q_norm = normalize_text(query)
        m_num = re.search(r"(?:#|pregunta\s+|nro\.?\s*|numero\s+|n\s+)(\d{1,3})\b", q_norm)
        if not m_num:
            return []
        target_num = int(m_num.group(1))
        m_year = re.search(r"\b(201\d|202\d)\b", q_norm)
        target_year = int(m_year.group(1)) if m_year else None
        wants_a = bool(re.search(r"\bprueba\s+a\b|\b20\d{2}\s*a\b", q_norm))
        wants_b = bool(re.search(r"\bprueba\s+b\b|\b20\d{2}\s*b\b", q_norm))
        wants_enam = "enam" in q_norm
        wants_res = any(k in q_norm for k in ("conareme", "exun", "residentado"))

        hits = []
        for idx in pool_indices:
            q = self.questions[idx]
            if q.get("numero") != target_num:
                continue
            if target_year and q.get("anio") != target_year:
                continue
            ex_l = q.get("examen", "").lower()
            if wants_enam and "enam" not in ex_l:
                continue
            if wants_res and "enam" in ex_l:
                continue
            if wants_a and "prueba a" not in ex_l:
                continue
            if wants_b and "prueba b" not in ex_l:
                continue
            hits.append(idx)
        return hits[:5]

    def search(
        self,
        query: str,
        top_k: int = 6,
        categoria_filter: str | None = None,
        exam_filter: str | None = None,
        specialty_filter: str | None = None,
        year_range: tuple[int, int] | None = None,
    ) -> list[dict[str, Any]]:
        if not self.questions or self.matrix is None or not query.strip():
            return []

        valid_indices = []
        for idx, q in enumerate(self.questions):
            if categoria_filter and categoria_filter != "Todas" and q.get("categoria") != categoria_filter:
                continue
            if exam_filter and exam_filter != "Todos" and q.get("examen") != exam_filter:
                continue
            if specialty_filter and specialty_filter != "Todas" and q.get("especialidad") != specialty_filter:
                continue
            if year_range:
                yr = int(q.get("anio", 2025))
                if yr < year_range[0] or yr > year_range[1]:
                    continue
            valid_indices.append(idx)

        if not valid_indices:
            return []

        results: list[dict[str, Any]] = []
        added_idx: set[int] = set()

        # 1. Referencias exactas primero
        for idx in self._exact_ref_matches(query, valid_indices):
            item = dict(self.questions[idx])
            item["_score"] = 1.0
            results.append(item)
            added_idx.add(idx)

        # 2. Similitud TF-IDF
        q_vec = self.vectorizer.transform([normalize_text(query)])
        sims = cosine_similarity(q_vec, self.matrix).flatten()

        valid_set = set(valid_indices)
        ranked = sims.argsort()[::-1]
        for idx_np in ranked:
            idx = int(idx_np)
            if idx not in valid_set or idx in added_idx:
                continue
            score = float(sims[idx])
            if score <= 0.015 and len(results) >= 3:
                break
            item = dict(self.questions[idx])
            item["_score"] = round(score, 4)
            results.append(item)
            added_idx.add(idx)
            if len(results) >= top_k:
                break

        return results[:top_k]
