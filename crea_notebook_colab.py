"""
Impacchetta questa cartella in un unico notebook per Google Colab.

Uso:  py crea_notebook_colab.py            (senza i PDF: notebook leggero)
      py crea_notebook_colab.py --tutto    (anche i PDF: notebook pesante)

Crea "project_colab.ipynb": caricalo su Colab ed esegui le celle in ordine.
"""
import base64
import io
import json
import sys
import textwrap
import zipfile
from pathlib import Path

CARTELLA = Path(__file__).resolve().parent
NOTEBOOK = CARTELLA / "project_colab.ipynb"
CARTELLE_ESCLUSE = {".git", ".venv", "venv", "__pycache__", ".ipynb_checkpoints"}


def file_da_includere(tutto):
    for f in sorted(CARTELLA.rglob("*")):
        rel = f.relative_to(CARTELLA)
        if not f.is_file() or CARTELLE_ESCLUSE & set(rel.parts):
            continue
        if f in (NOTEBOOK, Path(__file__).resolve()):
            continue
        if f.suffix.lower() == ".pdf" and not tutto:
            continue
        yield f, rel.as_posix()


def cella(tipo, testo, **metadata):
    c = {"cell_type": tipo, "metadata": metadata,
         "source": testo.splitlines(keepends=True)}
    if tipo == "code":
        c.update(execution_count=None, outputs=[])
    return c


def main():
    tutto = "--tutto" in sys.argv[1:]

    memoria = io.BytesIO()
    with zipfile.ZipFile(memoria, "w", zipfile.ZIP_LZMA) as z:
        for f, nome in file_da_includere(tutto):
            z.write(f, nome)
            print(f"  + {nome}")
    dati = "\n".join(textwrap.wrap(base64.b64encode(memoria.getvalue()).decode(), 1000))

    estrai = (
        "#@title Estrai i file del progetto (esegui questa cella per prima)\n"
        "import base64, io, os, zipfile\n"
        'DATI = """\n' + dati + '\n"""\n'
        'os.makedirs("/content/project", exist_ok=True)\n'
        "with zipfile.ZipFile(io.BytesIO(base64.b64decode(DATI))) as z:\n"
        '    z.extractall("/content/project")\n'
        '    print("\\n".join(z.namelist()))\n'
        "del DATI\n"
        'os.chdir("/content/project")'
    )
    nb = {
        "cells": [
            cella("markdown", "# Progetto\nI file vengono estratti in `/content/project`."),
            cella("code", estrai, cellView="form"),
            cella("code", "%run preprocessing.py"),
        ],
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    print(f"\nCreato {NOTEBOOK.name} ({NOTEBOOK.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
