
"""
nb_build.py
Assembles all nb_cells_p*.py parts into a single Sepsis_XAI_e2e.ipynb file.
Run: python3 nb_build.py
"""
import json, sys, importlib.util, os

NB_DIR  = os.path.dirname(os.path.abspath(__file__))
OUT_NB  = os.path.join(NB_DIR, "Sepsis_XAI_e2e.ipynb")

def load_part(fname):
    path = os.path.join(NB_DIR, fname)
    spec = importlib.util.spec_from_file_location("mod", path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def code_cell(src):
    return {"cell_type":"code","execution_count":None,"metadata":{},
            "outputs":[],"source": src if isinstance(src, list) else [src]}

def md_cell(src):
    return {"cell_type":"markdown","metadata":{},
            "source": src if isinstance(src, list) else [src]}

cells = []

# ─── Load parts ───────────────────────────────────────────────────────────────
p1 = load_part("nb_cells_p1.py")
p2 = load_part("nb_cells_p2.py")
p3 = load_part("nb_cells_p3.py")
p4 = load_part("nb_cells_p4.py")
p5 = load_part("nb_cells_p5.py")
p6 = load_part("nb_cells_p6.py")

# ─── Phase 1 ──────────────────────────────────────────────────────────────────
cells.append(md_cell(["# Temporal Sepsis XAI — End-to-End Research Notebook\n",
                       "**Phases 1–14** | Mac mini M4 Local Execution | IEEE Conference Publication\n",
                       "\n> ⚠️ **Data leakage fix applied**: `sofa_score`, `apache_iv`, `qsofa`, ",
                       "`sirs_criteria` removed from features (they encode the label by definition).\n"]))
cells.append(md_cell(p1.C0_MD))
cells.append(code_cell(p1.C1))
cells.append(code_cell(p1.C2))
cells.append(code_cell(p1.C3))
cells.append(code_cell(p1.C4))
cells.append(code_cell(p1.C5))

# ─── Phase 2 ──────────────────────────────────────────────────────────────────
cells.append(md_cell(p1.C6_MD))
cells.append(code_cell(p1.C6))
cells.append(code_cell(p1.C7))
cells.append(code_cell(p1.C8))

# ─── Phase 3 ──────────────────────────────────────────────────────────────────
cells.append(md_cell(p2.C9_MD))
cells.append(code_cell(p2.C9))
cells.append(code_cell(p2.C10))
cells.append(code_cell(p2.C11))
cells.append(code_cell(p2.C12))
cells.append(code_cell(p2.C13))
cells.append(code_cell(p2.C14))

# ─── Phase 4 ──────────────────────────────────────────────────────────────────
cells.append(md_cell(p2.C15_MD))
cells.append(code_cell(p2.C15))

# ─── Phase 5 ──────────────────────────────────────────────────────────────────
cells.append(md_cell(p3.C16_MD))
cells.append(code_cell(p3.C16))

# ─── Phase 6 ──────────────────────────────────────────────────────────────────
cells.append(md_cell(p3.C17_MD))
cells.append(code_cell(p3.C17))
cells.append(code_cell(p3.C18))
cells.append(code_cell(p3.C19))

# ─── Phase 7 ──────────────────────────────────────────────────────────────────
cells.append(md_cell(p3.C20_MD))
cells.append(code_cell(p3.C20))

# ─── Phase 8 ──────────────────────────────────────────────────────────────────
cells.append(md_cell(p4.C21_MD))
cells.append(code_cell(p4.C21))
cells.append(code_cell(p4.C22))
cells.append(code_cell(p4.C23))

# ─── Phase 9 ──────────────────────────────────────────────────────────────────
cells.append(md_cell(p4.C24_MD))
cells.append(code_cell(p4.C24))
cells.append(code_cell(p4.C25))

# ─── Phase 10 ─────────────────────────────────────────────────────────────────
cells.append(md_cell(p5.C26_MD))
cells.append(code_cell(p5.C26))
cells.append(code_cell(p5.C27))
cells.append(code_cell(p5.C28))

# ─── Phase 11 ─────────────────────────────────────────────────────────────────
cells.append(md_cell(p5.C29_MD))
cells.append(code_cell(p5.C29))
cells.append(code_cell(p5.C30))

# ─── Phase 12 ─────────────────────────────────────────────────────────────────
cells.append(md_cell(p6.C31_MD))
cells.append(code_cell(p6.C31))
cells.append(code_cell(p6.C32))

# ─── Phase 13 ─────────────────────────────────────────────────────────────────
cells.append(md_cell(p6.C33_MD))
cells.append(code_cell(p6.C33))
cells.append(code_cell(p6.C34))

# ─── Phase 14 ─────────────────────────────────────────────────────────────────
cells.append(md_cell(p6.C35_MD))
cells.append(code_cell(p6.C35))
cells.append(code_cell(p6.C36))
cells.append(code_cell(p6.C37))

# ─── Assemble notebook ────────────────────────────────────────────────────────
notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.13.9"
        }
    },
    "cells": cells,
}

with open(OUT_NB, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"✓ Notebook written: {OUT_NB}")
print(f"  Total cells: {len(cells)}")
print(f"  Code cells : {sum(1 for c in cells if c['cell_type']=='code')}")
print(f"  MD cells   : {sum(1 for c in cells if c['cell_type']=='markdown')}")
