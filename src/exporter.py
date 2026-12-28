"""
Exportadores profesionales para agentemed:
- Examen formulado imprimible en HTML limpio (listo para Ctrl+P -> PDF),
  en versión Sin Claves (para rendir) o Solucionario con Contexto Clínico.
- Excel (.xlsx) estilizado en paleta azul-verde médica.
- Cuaderno de repaso en Markdown (.md).
"""

from __future__ import annotations

import html
import io
from datetime import datetime
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill


def export_exam_html(
    title: str,
    questions: list[dict[str, Any]],
    cache: dict[str, dict[str, Any]] | None = None,
    include_solutions: bool = False,
) -> str:
    """Genera un examen formulado imprimible en HTML minimalista azul-verde."""
    cache = cache or {}
    now_str = datetime.now().strftime("%d/%m/%Y %H:%M")
    subtitle = "Solucionario con Claves y Contexto Clínico" if include_solutions else "Hoja de Examen para Práctica"

    blocks: list[str] = []
    answer_grid: list[str] = []

    for idx, q in enumerate(questions, start=1):
        sol = cache.get(q["id"], {})
        clave = q.get("clave_oficial") or sol.get("clave_correcta") or ""
        opts_html = []
        for k, v in sorted(q.get("opciones", {}).items()):
            is_ans = include_solutions and clave and k == clave
            cls = "opt opt-correct" if is_ans else "opt"
            badge = " <span class='ans-tag'>Correcta</span>" if is_ans else ""
            opts_html.append(f"<div class='{cls}'><strong>{k}.</strong> {html.escape(v)}{badge}</div>")

        ctx_html = ""
        if include_solutions:
            ctx_text = sol.get("contexto_clinico") or sol.get("razonamiento_clinico") or ""
            perla = sol.get("perla_examen") or sol.get("perla_conareme") or ""
            if clave:
                answer_grid.append(f"<div class='key-cell'><span>{idx}</span><strong>{clave}</strong></div>")
            if ctx_text or perla:
                ctx_html = (
                    "<div class='ctx-box'>"
                    + (f"<p><strong>Contexto clínico:</strong> {html.escape(ctx_text)}</p>" if ctx_text else "")
                    + (f"<p class='pearl'><strong>Perla clave:</strong> {html.escape(perla)}</p>" if perla else "")
                    + "</div>"
                )

        meta = f"{q.get('examen', '')} · #{q.get('numero', '')} · {q.get('especialidad', '')}"
        blocks.append(
            f"""
            <article class="q-card">
                <div class="q-meta">{html.escape(meta)}</div>
                <div class="q-stem"><strong>{idx}.</strong> {html.escape(q.get('enunciado', ''))}</div>
                <div class="opts">{''.join(opts_html)}</div>
                {ctx_html}
            </article>
            """
        )

    key_section = ""
    if include_solutions and answer_grid:
        key_section = (
            "<section class='keys-section'><h2>Hoja de Claves</h2>"
            f"<div class='keys-grid'>{''.join(answer_grid)}</div></section>"
        )

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<title>agentemed — {html.escape(title)}</title>
<style>
  :root {{ --blue:#0B3D60; --teal:#0D9488; --mint:#ECFDF5; --bg:#F4F8FB; --text:#0F172A; --muted:#64748B; }}
  * {{ box-sizing:border-box; }}
  body {{ font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; background:var(--bg); color:var(--text); margin:0; padding:28px; }}
  .wrap {{ max-width:860px; margin:0 auto; background:#fff; border-radius:14px; padding:32px 36px; box-shadow:0 4px 20px rgba(11,61,96,.08); }}
  header {{ border-bottom:2px solid var(--teal); padding-bottom:14px; margin-bottom:24px; display:flex; justify-content:space-between; align-items:flex-end; }}
  .brand {{ font-size:1.35rem; font-weight:800; color:var(--blue); letter-spacing:-0.4px; }}
  .brand span {{ color:var(--teal); }}
  .meta-top {{ text-align:right; font-size:0.84rem; color:var(--muted); }}
  h1 {{ font-size:1.18rem; margin:6px 0 0; color:var(--text); }}
  .q-card {{ border:1px solid #E2EDF5; border-left:4px solid var(--teal); border-radius:10px; padding:14px 18px; margin-bottom:14px; page-break-inside:avoid; }}
  .q-meta {{ font-size:0.76rem; color:var(--teal); font-weight:600; margin-bottom:6px; text-transform:uppercase; letter-spacing:0.3px; }}
  .q-stem {{ font-size:0.97rem; line-height:1.5; margin-bottom:10px; }}
  .opts {{ display:grid; grid-template-columns:1fr 1fr; gap:6px 16px; }}
  .opt {{ font-size:0.9rem; padding:5px 8px; border-radius:6px; background:#F8FAFC; }}
  .opt-correct {{ background:var(--mint); border:1px solid #10B981; color:#065F46; font-weight:600; }}
  .ans-tag {{ background:#10B981; color:#fff; font-size:0.7rem; padding:1px 6px; border-radius:999px; margin-left:6px; }}
  .ctx-box {{ margin-top:10px; background:#F0F9FF; border-left:3px solid #0284C7; padding:10px 12px; border-radius:6px; font-size:0.86rem; line-height:1.45; }}
  .ctx-box p {{ margin:4px 0; }}
  .pearl {{ color:#065F46; }}
  .keys-section {{ margin-top:26px; padding-top:16px; border-top:1px solid #E2EDF5; page-break-before:auto; }}
  .keys-section h2 {{ font-size:1rem; color:var(--blue); margin-bottom:10px; }}
  .keys-grid {{ display:grid; grid-template-columns:repeat(10, 1fr); gap:6px; }}
  .key-cell {{ border:1px solid #CBD5E1; border-radius:6px; text-align:center; padding:4px; font-size:0.82rem; }}
  .key-cell span {{ display:block; font-size:0.7rem; color:var(--muted); }}
  .key-cell strong {{ color:var(--blue); }}
  @media print {{ body {{ background:#fff; padding:0; }} .wrap {{ box-shadow:none; padding:12px; }} }}
</style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <div class="brand">agente<span>med</span></div>
        <h1>{html.escape(title)}</h1>
      </div>
      <div class="meta-top">
        <div><strong>{subtitle}</strong></div>
        <div>{len(questions)} preguntas · Generado {now_str}</div>
      </div>
    </header>
    {''.join(blocks)}
    {key_section}
  </div>
</body>
</html>"""


def export_bank_to_excel(
    questions: list[dict[str, Any]],
    cache: dict[str, dict[str, Any]] | None = None,
) -> bytes:
    """Genera un archivo .xlsx estilizado con paleta azul-verde de agentemed."""
    cache = cache or {}
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "agentemed_banco"

    headers = [
        "Categoría", "Año", "Examen", "N°", "Especialidad", "Enunciado",
        "Opción A", "Opción B", "Opción C", "Opción D", "Opción E",
        "Clave Oficial", "Clave IA", "Tema Específico",
        "Perla Clave", "Contexto Clínico",
    ]
    ws.append(headers)

    header_fill = PatternFill("solid", fgColor="0B3D60")
    header_font = Font(bold=True, color="FFFFFF", size=11)
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    zebra_fill = PatternFill("solid", fgColor="F0F9F8")

    for idx, q in enumerate(questions, start=2):
        opts = q.get("opciones", {})
        sol = cache.get(q["id"], {})
        row = [
            q.get("categoria", ""),
            q.get("anio", ""),
            q.get("examen", ""),
            q.get("numero", ""),
            sol.get("especialidad") or q.get("especialidad", ""),
            q.get("enunciado", ""),
            opts.get("A", ""),
            opts.get("B", ""),
            opts.get("C", ""),
            opts.get("D", ""),
            opts.get("E", ""),
            q.get("clave_oficial") or "",
            sol.get("clave_correcta", ""),
            sol.get("tema_especifico", ""),
            sol.get("perla_examen") or sol.get("perla_conareme", ""),
            sol.get("contexto_clinico") or sol.get("razonamiento_clinico", ""),
        ]
        ws.append(row)
        for col_i, cell in enumerate(ws[idx], start=1):
            if idx % 2 == 0:
                cell.fill = zebra_fill
            cell.alignment = Alignment(
                vertical="top",
                horizontal="center" if col_i in (2, 4, 12, 13) else "left",
                wrap_text=True,
            )

    widths = [24, 7, 30, 6, 24, 52, 22, 22, 22, 22, 20, 12, 11, 28, 36, 55]
    for col_idx, w in enumerate(widths, start=1):
        col_letter = openpyxl.utils.get_column_letter(col_idx)
        ws.column_dimensions[col_letter].width = w

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def export_simulacro_markdown(
    title: str,
    items: list[dict[str, Any]],
    score_pct: float,
    correct_count: int,
    total_count: int,
) -> str:
    """Genera un cuaderno de repaso con claves y contexto en Markdown."""
    lines = [
        f"# agentemed — {title}",
        f"- **Puntaje:** {correct_count}/{total_count} ({score_pct:.1f}%) · **Nota (0-20):** {(score_pct / 5.0):.2f}\n",
        "---\n",
    ]
    for idx, it in enumerate(items, 1):
        status = "✅ CORRECTA" if it["is_correct"] else "❌ INCORRECTA"
        q = it["question"]
        sol = it.get("solution") or {}
        lines.append(f"## {idx}. {q['examen']} #{q['numero']} ({status})")
        lines.append(f"**Especialidad:** {sol.get('especialidad') or q.get('especialidad')} | **Año:** {q.get('anio', '')}")
        lines.append(f"\n{q['enunciado']}\n")
        for k, v in sorted(q["opciones"].items()):
            mark = ""
            if k == it["correct_key"]:
                mark = " ✅ *(Clave)*"
            elif k == it["user_answer"] and not it["is_correct"]:
                mark = " ❌ *(Tu respuesta)*"
            lines.append(f"- **{k}.** {v}{mark}")
        ctx = sol.get("contexto_clinico") or sol.get("razonamiento_clinico") or ""
        if ctx:
            lines.append(f"\n**Contexto Clínico:** {ctx}")
        perla = sol.get("perla_examen") or sol.get("perla_conareme") or ""
        if perla:
            lines.append(f"\n> **Perla clave:** {perla}")
        lines.append("\n---\n")
    return "\n".join(lines)
