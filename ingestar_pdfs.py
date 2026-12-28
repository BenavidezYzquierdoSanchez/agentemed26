"""
Script CLI de ingesta masiva para agentemed.
Coloca PDFs nuevos en `data/pdfs/` y ejecuta:

    python ingestar_pdfs.py --excel
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from src.exporter import export_bank_to_excel
from src.parser import parse_pdf_folder


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingesta masiva de PDFs médicos en agentemed.")
    parser.add_argument("--dir", default=os.path.join("data", "pdfs"))
    parser.add_argument("--out", default=os.path.join("data", "banco_maestro.json"))
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--excel", action="store_true")
    args = parser.parse_args()

    if not os.path.isdir(args.dir):
        print(f"No existe la carpeta: {args.dir}")
        sys.exit(1)

    new_qs, reports = parse_pdf_folder(args.dir)
    if not reports:
        print(f"No se encontraron archivos PDF en {args.dir}")
        return

    for r in reports:
        print(f"{r['archivo']:<42} | {r['paginas']:>3}p | {r['preguntas']:>4} pregs | claves={r['claves']:>3} | {r['estado']}")

    existing: list[dict] = []
    if not args.rebuild and os.path.exists(args.out):
        with open(args.out, "r", encoding="utf-8") as f:
            existing = json.load(f)

    by_id = {q["id"]: q for q in existing}
    added = 0
    for q in new_qs:
        if q["id"] not in by_id:
            by_id[q["id"]] = q
            added += 1

    merged = list(by_id.values())
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, separators=(",", ":"))

    print(f"\n✅ agentemed actualizado: +{added} nuevas preguntas (Total: {len(merged)})")
    if args.excel:
        xlsx_path = args.out.rsplit(".", 1)[0] + ".xlsx"
        with open(xlsx_path, "wb") as f:
            f.write(export_bank_to_excel(merged))
        print(f"📊 Excel exportado en: {xlsx_path}")


if __name__ == "__main__":
    main()
