"""Build notebooks/*.ipynb from their .py sources.

    python scripts/build_notebook.py              # build all
    python scripts/build_notebook.py explore_data # build one

Cells split on `# %%`. `# %% [markdown]` makes a markdown cell, with the
leading `# ` stripped from each line.

The .py files are the version-controlled artefacts and the .ipynb are
generated, so diffs stay readable and notebook JSON never has to be merged by
hand. Edit the .py, never the .ipynb.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"


def build_cells(text: str) -> list[dict]:
    cells: list[dict] = []
    kind, buffer = "code", []

    def flush() -> None:
        body = "\n".join(buffer).strip("\n")
        if not body:
            return
        if kind == "markdown":
            body = "\n".join(
                line[2:] if line.startswith("# ") else line.lstrip("#")
                for line in body.splitlines()
            )
            cells.append(
                {"cell_type": "markdown", "metadata": {}, "source": body.splitlines(True)}
            )
        else:
            cells.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": body.splitlines(True),
                }
            )

    for line in text.splitlines():
        if line.startswith("# %%"):
            flush()
            kind = "markdown" if "[markdown]" in line else "code"
            buffer = []
            continue
        buffer.append(line)
    flush()
    return cells


def build(source: Path) -> Path:
    target = source.with_suffix(".ipynb")
    notebook = {
        "cells": build_cells(source.read_text()),
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    target.write_text(json.dumps(notebook, indent=1))
    print(f"wrote {target.name} ({len(notebook['cells'])} cells)")
    return target


def main() -> None:
    names = sys.argv[1:]
    if names:
        sources = [NOTEBOOKS / f"{name.removesuffix('.py')}.py" for name in names]
        missing = [s for s in sources if not s.exists()]
        if missing:
            raise SystemExit(f"no such notebook source: {[str(m) for m in missing]}")
    else:
        sources = sorted(NOTEBOOKS.glob("*.py"))

    for source in sources:
        build(source)


if __name__ == "__main__":
    main()
