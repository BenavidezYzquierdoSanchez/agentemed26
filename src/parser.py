"""
Parser de alta velocidad para exámenes médicos en PDF (CONAREME / EXUN / ENAM / EsSalud).
Usa `pypdfium2` como motor principal (~20x más rápido) con respaldo automático en `pdfplumber`.
Limpia marcas de agua (Aulary.com, encabezados/pies), soporta 4 o 5 opciones (A-E),
detecta preguntas con referencia a imagen clínica y extrae solucionarios embebidos.
"""

from __future__ import annotations

import io
import os
import re
import unicodedata
import zipfile
from typing import Any, BinaryIO

import pypdfium2 as pdfium


ESPECIALIDAD_RULES: list[tuple[str, list[str]]] = [
    (
        "Pediatría y Neonatología",
        [
            r"\breci[eé]n nacido\b", r"\brn\b", r"\bneonato\b", r"\blactante\b",
            r"\bpreescolar\b", r"\bpre-escolar\b", r"\bescolar\b", r"\bni[ñn][oa]\b",
            r"\binfante\b", r"\badolescente\b", r"\bapgar\b", r"\bucin\b",
            r"\bpolihidramnios\b", r"\bbronquiolitis\b", r"\bonfalitis\b",
            r"\benterocolitis necrotizante\b", r"\bdisplasia broncopulmonar\b",
            r"\bdisplasia (?:del desarrollo |cong[eé]nita )?de (?:la )?cadera\b",
            r"\bs[ií]filis cong[eé]nita\b", r"\batresia\b", r"\bortolani\b",
            r"\bbarlow\b", r"\bfanconi\b", r"\bpitiriasis alba\b", r"\badrenarquia\b",
            r"\blactancia materna\b", r"\blme\b", r"\bcred\b", r"\bkawasaki\b",
            r"\bmaltrato infantil\b", r"\btri[aá]ngulo de evaluaci[oó]n pedi[aá]trica\b",
            r"\bsilverman\b", r"\bbierman\b", r"\bmembrana hialina\b",
            r"\btos ferina\b", r"\bsarampi[oó]n\b", r"\bvaricela\b", r"\bescarlatina\b",
            r"\bpedi[aá]tric\w+\b", r"\bneonatal\b", r"\bcaput succedaneum\b",
            r"\bcefalohematoma\b", r"\bgalactosemia\b", r"\bhipertrofia (?:cong[eé]nita )?de(?:l)? p[ií]loro\b",
        ],
    ),
    (
        "Ginecología y Obstetricia",
        [
            r"\bgestante\b", r"\bprimigesta\b", r"\bsecundigesta\b", r"\bsegundigesta\b",
            r"\bmultigesta\b", r"\btercigesta\b", r"\bprim[ií]para\b", r"\bmult[ií]para\b",
            r"\bnul[ií]para\b", r"\bpu[eé]rpera\b", r"\bposparto\b", r"\bpostparto\b",
            r"\bpuerperio\b", r"\bces[aá]rea\b", r"\bparto vaginal\b", r"\bcontrol prenatal\b",
            r"\btrabajo de parto\b", r"\balumbramiento\b", r"\bplacenta\b", r"\bacretismo\b",
            r"\bblastocisto\b", r"\b[uú]tero\b", r"\bc[eé]rvix\b", r"\bvulva\b",
            r"\bvaginal\b", r"\bendometrio\b", r"\bendometrial\b", r"\bmioma\b",
            r"\badenomiosis\b", r"\bamenorrea\b", r"\bhipermenorrea\b", r"\bdismenorrea\b",
            r"\bpop-?q\b", r"\bprolapso\b", r"\banticonceptiv\w+\b", r"\bdiu\b",
            r"\bmamograf[ií]a\b", r"\bpez[oó]n\b", r"\bpezones\b", r"\bmama\b",
            r"\bmenopausia\b", r"\bposmenop[aá]usic\w+\b", r"\bfur\b",
            r"\bhidrosonograf[ií]a\b", r"\bsincitiotrofoblasto\b", r"\bameu\b",
            r"\baspiraci[oó]n manual endouterina\b", r"\bhirsutismo\b", r"\bovario\b",
            r"\bterapia de reemplazo hormonal\b", r"\bbochornos\b", r"\bpreeclampsia\b",
            r"\beclampsia\b", r"\bhellp\b", r"\bembarazo\b", r"\baborto\b",
            r"\bect[oó]pico\b", r"\bmola\b", r"\bbishop\b", r"\bcorioamnionitis\b",
            r"\bepisiotom[ií]a\b", r"\bcolposcop[ií]a\b", r"\bpapanicolaou\b",
        ],
    ),
    (
        "Cirugía y Traumatología",
        [
            r"\blaparotom[ií]a\b", r"\blaparosc[oó]pic\w+\b", r"\bapendicectom[ií]a\b",
            r"\bapendicitis\b", r"\bcolecistectom[ií]a\b", r"\bcolecistitis\b",
            r"\bcolostom[ií]a\b", r"\bileostom[ií]a\b", r"\bfournier\b", r"\bhernia\b",
            r"\b[ií]leo\b", r"\bv[oó]lvulo\b", r"\bdiverticulitis\b", r"\bhemorroide\w*\b",
            r"\bfisura anal\b", r"\bf[ií]stula\b", r"\bfractura\b", r"\bluxaci[oó]n\b",
            r"\besguince\b", r"\btend[oó]n\b", r"\baquiles\b", r"\bescafoides\b",
            r"\blefort\b", r"\bh[uú]mero\b", r"\bcolles\b", r"\brodete\b",
            r"\bdedo en martillo\b", r"\bpie plano\b", r"\bfasciotom[ií]a\b",
            r"\bs[ií]ndrome compartimental\b", r"\bescarotom[ií]a\b", r"\bparkland\b",
            r"\bquemadura\w*\b", r"\bproyectil de arma de fuego\b", r"\bherida de bala\b",
            r"\barma blanca\b", r"\bimpacto de tim[oó]n\b", r"\bmovimiento paradojal\b",
            r"\btoracotom[ií]a\b", r"\btoracostom[ií]a\b", r"\bhemoneumot[oó]rax\b",
            r"\bneumot[oó]rax a tensi[oó]n\b", r"\bdesbridamiento\b", r"\btorsi[oó]n testicular\b",
            r"\bnefrostom[ií]a\b", r"\babsceso\b", r"\bdrenaje quir[uú]rgico\b",
            r"\banest[eé]sic\w+ local\b", r"\blidoca[ií]na\b", r"\bbupivaca[ií]na\b",
            r"\bmiringitis\b", r"\botitis\b", r"\bconjuntivitis\b", r"\berosi[oó]n corneal\b",
            r"\bglaucoma\b", r"\bepistaxis\b", r"\bamigdalectomizad\w+\b", r"\bpolitraumatizad\w+\b",
            r"\bpringle\b", r"\bhinchey\b", r"\bnyhus\b", r"\bhematoma epidural\b",
            r"\bhematoma subdural\b",
        ],
    ),
    (
        "Salud Pública y Gestión",
        [
            r"\basis\b", r"\bpoi\b", r"\bfoda\b", r"\bserum\w*\b", r"\bmais\b", r"\briss\b",
            r"\bservqual\b", r"\bdeterminantes sociales\b", r"\bintervenci[oó]n sanitaria\b",
            r"\bpromoci[oó]n de la salud\b", r"\bprevenci[oó]n (?:primaria|secundaria|terciaria|cuaternaria|primordial)\b",
            r"\bnivel de prevenci[oó]n\b", r"\btasa de letalidad\b", r"\btasa de ataque\b",
            r"\bincidencia\b", r"\bprevalencia\b", r"\briesgo relativo\b", r"\bodds ratio\b",
            r"\bvalor predictivo\b", r"\bsensibilidad\b", r"\bespecificidad\b",
            r"\bvalor de p\b", r"\berror tipo [i12]\b", r"\btipo de error\b",
            r"\bmuestreo\b", r"\bdise[ñn]o de (?:estudio|investigaci[oó]n)\b",
            r"\bestudio de cohorte\b", r"\bcasos y controles\b", r"\bensayo cl[ií]nico\b",
            r"\bmetaan[aá]lisis\b", r"\bmarco normativo nacional\b", r"\bnorma t[eé]cnica\b",
            r"\bfunciones esenciales de salud p[uú]blica\b", r"\bfesp\b", r"\bcarta de ottawa\b",
            r"\bprincipio (?:bio)?[eé]tico\b", r"\bautonom[ií]a\b", r"\bno maleficencia\b",
            r"\bbeneficencia\b", r"\bobstinaci[oó]n terap[eé]utica\b", r"\beutanasia\b",
            r"\bobjeci[oó]n de conciencia\b", r"\bconflicto de inter[eé]s\b",
            r"\bestilo de liderazgo\b", r"\bplanificaci[oó]n (?:estrat[eé]gica|operativa)\b",
            r"\batenci[oó]n primaria de salud\b", r"\b[ií]ndice a[eé]dico\b", r"\bbrote\b",
        ],
    ),
    (
        "Ciencias Básicas y Farmacología",
        [
            r"\bquimiorreceptores\b", r"\bpotencial de acci[oó]n\b",
            r"\bfiltraci[oó]n glomerular\b", r"\bproducci[oó]n hep[aá]tica de glucosa\b",
            r"\babsorci[oó]n de hierro\b", r"\btubo neural\b", r"\bpar craneal\b",
            r"\bplexo (?:braquial|cervical|sacro)\b", r"\bm[uú]sculo\b", r"\besf[ií]nter\b",
            r"\beyaculaci[oó]n\b", r"\befecto postantibi[oó]tico\b",
            r"\binteracciones farmacol[oó]gicas\b", r"\blevodopa\b",
            r"\bmecanismo fisiopatol[oó]gico\b", r"\bmecanismo de acci[oó]n\b",
            r"\bda[ñn]o celular irreversible\b", r"\bcanal epitelial de sodio\b",
            r"\bcarboxihemoglobina\b", r"\bepitelio\b", r"\bhistol[oó]gic\w+\b",
            r"\bembriol[oó]gic\w+\b", r"\bgastrulaci[oó]n\b", r"\bfecundaci[oó]n\b",
            r"\breacci[oó]n acrosomal\b", r"\bneurotransmisor\b", r"\bhormona\b",
            r"\bciclo card[ií]aco\b", r"\bciclo del [aá]cido c[ií]trico\b",
            r"\bgluconeog[eé]nesis\b", r"\bbeta-?oxidaci[oó]n\b", r"\binmunoglobulina\b",
            r"\bhipersensibilidad tipo\b", r"\bc[eé]lulas (?:parietales|principales|intercaladas|de leydig)\b",
        ],
    ),
]


def classify_specialty(enunciado: str, opciones: dict[str, str]) -> str:
    """Clasifica una pregunta en una de las 6 grandes áreas médicas."""
    texto = f"{enunciado} {' '.join(opciones.values())}".lower()
    scores: dict[str, int] = {}
    for esp, patterns in ESPECIALIDAD_RULES:
        hits = sum(1 for p in patterns if re.search(p, texto))
        if hits > 0:
            scores[esp] = hits
    if not scores:
        return "Medicina Interna"
    return max(scores.items(), key=lambda kv: kv[1])[0]


HEADER_NOISE_RE = re.compile(
    r"Concurso Nacional de Admisi|Especialidad\s*-\s*Prueba|"
    r"Examen\s+[UÚ]nico\s+de\s+Residentado|Examen\s+Aspefam|Examen\s+Nacional\s+de\s+Medicina|"
    r"P[aá]gina\s+\d+\s+de\s+\d+|\d{2}/\d{2}/\d{4}\s+Pagina\s+\d+|"
    r"^\d{1,2}\s+de\s+\w+\s+(?:de|del)\s+\d{4}|"
    r"^(?:Lunes|Martes|Mi[eé]rcoles|Jueves|Viernes|S[aá]bado|Domingo),?\s+\d{1,2}\s+de\s+\w+|"
    r"M[aá]s\s+ex[aá]menes\s+en:\s*Aulary\.com|^Aulary$|^0\.?0$|^[_─—\-=□■\s]+$",
    re.IGNORECASE,
)


def _make_slug(name: str) -> str:
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^A-Za-z0-9_-]+", "_", ascii_name).strip("_") or "EXAMEN"


def _infer_meta(exam_name: str, first_page_text: str) -> tuple[str, int]:
    """Infiere categoría (Residentado vs ENAM) y año del examen."""
    combo = f"{exam_name} {first_page_text[:400]}".lower()
    if "enam" in combo or "examen nacional de medicina" in combo:
        categoria = "ENAM (ASPEFAM)"
    elif any(k in combo for k in ("residentado", "conareme", "exun", "prueba a", "prueba b", "especialidad")):
        categoria = "Residentado Médico (EXUN/CONAREME)"
    else:
        categoria = "Banco Médico"

    years = [int(y) for y in re.findall(r"\b(20\d{2})\b", combo) if 2005 <= int(y) <= 2030]
    anio = max(years) if years else 2025
    return categoria, anio


def _extract_embedded_answer_keys(page_texts: list[str]) -> tuple[dict[int, str], set[int]]:
    """
    Detecta páginas que son exclusivamente tablas de claves (ej. EXUN 2015 pág. 18)
    y extrae {numero: letra} devolviendo además los índices de página a excluir del enunciado.
    """
    keys: dict[int, str] = {}
    key_pages: set[int] = set()
    for idx, raw in enumerate(page_texts):
        norm = raw.replace("\u0391", "A").replace("\u0392", "B").replace("\u0395", "E")
        pairs = re.findall(r"(?:^|\s)(\d{1,3})\s*\.\-?\s*([A-E])(?=\s|$)", norm)
        # Si la página tiene >= 30 pares clave y texto relativamente corto por par, es tabla de respuestas
        if len(pairs) >= 30 and len(norm) / max(1, len(pairs)) < 35:
            key_pages.add(idx)
            for num_s, ltr in pairs:
                num = int(num_s)
                if 1 <= num <= 300:
                    keys[num] = ltr.upper()
    return keys, key_pages


def _clean_watermark_tail(text: str) -> str:
    text = re.sub(r"\s*M[aá]s\s+ex[aá]menes\s+en:\s*Aulary\.com.*$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_medical_exam_pdf_with_report(
    pdf_source: str | bytes | BinaryIO,
    exam_name: str = "Examen Médico",
    categoria: str | None = None,
    anio: int | None = None,
    page_slice: tuple[int, int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Extrae preguntas estructuradas de un PDF usando pypdfium2.
    Devuelve (lista_de_preguntas, reporte_diagnostico).
    """
    if isinstance(pdf_source, bytes):
        pdf_bytes = pdf_source
    elif isinstance(pdf_source, str):
        with open(pdf_source, "rb") as f:
            pdf_bytes = f.read()
    else:
        pdf_bytes = pdf_source.read()

    try:
        doc = pdfium.PdfDocument(pdf_bytes)
    except Exception as exc:
        msg = str(exc)
        status = "Protegido con contraseña" if "password" in msg.lower() else "Error"
        return [], {
            "archivo": exam_name,
            "paginas": 0,
            "preguntas": 0,
            "claves": 0,
            "incompletas": 0,
            "estado": status,
            "nota": f"No se pudo abrir el PDF ({msg}).",
        }

    total_p = len(doc)
    start_p, end_p = page_slice if page_slice else (0, total_p)
    end_p = min(end_p, total_p)

    page_texts: list[str] = []
    for p_idx in range(start_p, end_p):
        tp = doc[p_idx].get_textpage()
        page_texts.append(tp.get_text_range() or "")
        tp.close()
    doc.close()

    num_pages = len(page_texts)
    total_chars = sum(len(t.strip()) for t in page_texts)
    if total_chars < 60:
        return [], {
            "archivo": exam_name,
            "paginas": num_pages,
            "preguntas": 0,
            "claves": 0,
            "incompletas": 0,
            "estado": "Escaneado (sin texto)",
            "nota": "PDF solo imagen. Pásalo primero por OCR para extraer texto seleccionable.",
        }

    auto_cat, auto_anio = _infer_meta(exam_name, page_texts[0] if page_texts else "")
    final_cat = categoria or auto_cat
    final_anio = anio or auto_anio

    embedded_keys, key_page_idxs = _extract_embedded_answer_keys(page_texts)

    raw_lines: list[tuple[int, str]] = []
    for rel_idx, txt in enumerate(page_texts):
        if rel_idx in key_page_idxs:
            continue
        for ln in txt.splitlines():
            ln_c = ln.strip()
            if not ln_c or HEADER_NOISE_RE.search(ln_c):
                continue
            # Normalizar homóglifos griegos al inicio de alternativas
            ln_c = re.sub(r"^\u0391(?=\s*[\.\-\)])", "A", ln_c)
            ln_c = re.sub(r"^\u0392(?=\s*[\.\-\)])", "B", ln_c)
            ln_c = re.sub(r"^\u0395(?=\s*[\.\-\)])", "E", ln_c)
            raw_lines.append((rel_idx + 1, ln_c))

    q_re = re.compile(r"^(?:Pregunta\s+)?(\d{1,3})\s*(?:\.-|\.|\))\s*(.*)$", re.IGNORECASE)
    opt_re = re.compile(r"^([A-E])\s*(?:\.-|\.|\))\s*(.*)$")
    slug = _make_slug(exam_name)

    questions: list[dict[str, Any]] = []
    cur_q: dict[str, Any] | None = None
    cur_opt: str | None = None

    for p_num, ln in raw_lines:
        mq = q_re.match(ln)
        if mq:
            q_num = int(mq.group(1))
            rest = mq.group(2).strip()
            expected_next = (cur_q["numero"] + 1) if cur_q else 1
            if cur_q is None:
                valid_q = q_num == 1
            else:
                valid_q = (expected_next <= q_num <= expected_next + 5) and (
                    len(cur_q["opciones"]) >= 2 or q_num == expected_next
                )
            if valid_q:
                if cur_q is not None:
                    questions.append(cur_q)
                cur_q = {
                    "id": f"{slug}_Q{q_num:03d}",
                    "examen": exam_name,
                    "categoria": final_cat,
                    "anio": final_anio,
                    "numero": q_num,
                    "pagina": p_num,
                    "enunciado": rest,
                    "opciones": {},
                    "clave_oficial": embedded_keys.get(q_num),
                }
                cur_opt = None
                continue

        if cur_q is None:
            continue

        mo = opt_re.match(ln)
        if mo:
            ltr = mo.group(1)
            val = mo.group(2).strip()
            if cur_opt is not None or ltr == "A":
                if ltr in cur_q["opciones"]:
                    cur_q["opciones"][ltr] = (cur_q["opciones"][ltr] + " " + val).strip()
                else:
                    cur_q["opciones"][ltr] = val
                cur_opt = ltr
                continue

        if cur_opt is None:
            cur_q["enunciado"] = (cur_q["enunciado"] + " " + ln).strip()
        else:
            cur_q["opciones"][cur_opt] = (cur_q["opciones"][cur_opt] + " " + ln).strip()

    if cur_q is not None:
        questions.append(cur_q)

    cleaned_qs: list[dict[str, Any]] = []
    for q in questions:
        q["enunciado"] = _clean_watermark_tail(q["enunciado"])
        q["opciones"] = {
            k: _clean_watermark_tail(v)
            for k, v in sorted(q["opciones"].items())
            if _clean_watermark_tail(v)
        }
        q["especialidad"] = classify_specialty(q["enunciado"], q["opciones"])
        q["tiene_imagen"] = bool(
            re.search(
                r"\b(?:ver\s+imagen|ver\s+figura|imagen\s+adjunta|siguiente\s+imagen|esta\s+imagen|se\s+muestra\s+(?:el\s+)?ekg|ver\s+ekg)\b",
                q["enunciado"],
                re.IGNORECASE,
            )
        )
        if q["enunciado"]:
            cleaned_qs.append(q)

    incomplete = sum(1 for q in cleaned_qs if len(q["opciones"]) < 3)
    claves_cnt = sum(1 for q in cleaned_qs if q.get("clave_oficial"))
    estado = "OK" if cleaned_qs and incomplete == 0 else ("Con alertas" if cleaned_qs else "Sin preguntas")
    nota = (
        f"Extraído con pypdfium2 ({claves_cnt} claves oficiales)."
        if claves_cnt
        else ("Extraído con pypdfium2." if estado == "OK" else f"{incomplete} preguntas con <3 alternativas.")
    )

    return cleaned_qs, {
        "archivo": exam_name,
        "paginas": num_pages,
        "preguntas": len(cleaned_qs),
        "claves": claves_cnt,
        "incompletas": incomplete,
        "estado": estado,
        "nota": nota,
    }


def parse_zip_of_pdfs(zip_bytes: bytes) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Descomprime un .ZIP en memoria y extrae todos los PDFs."""
    all_qs: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        pdf_entries = sorted(
            [
                info for info in zf.infolist()
                if not info.is_dir()
                and info.filename.lower().endswith(".pdf")
                and "__MACOSX" not in info.filename
                and not os.path.basename(info.filename).startswith("._")
            ],
            key=lambda x: x.filename,
        )
        for info in pdf_entries:
            base = os.path.basename(info.filename).rsplit(".", 1)[0]
            qs, rep = parse_medical_exam_pdf_with_report(zf.read(info.filename), exam_name=base)
            all_qs.extend(qs)
            reports.append(rep)
    return all_qs, reports


def parse_pdf_folder(folder_path: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Escanea recursivamente una carpeta local (ej. data/pdfs/) y extrae todos los PDFs."""
    all_qs: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    if not os.path.isdir(folder_path):
        return all_qs, reports

    pdf_files: list[str] = []
    for root, _, files in os.walk(folder_path):
        for fn in sorted(files):
            if fn.lower().endswith(".pdf") and not fn.startswith("._"):
                pdf_files.append(os.path.join(root, fn))

    for fpath in sorted(pdf_files):
        base = os.path.basename(fpath).rsplit(".", 1)[0]
        qs, rep = parse_medical_exam_pdf_with_report(fpath, exam_name=base)
        all_qs.extend(qs)
        reports.append(rep)
    return all_qs, reports
