"""Build notebooks/submission.ipynb from notebooks/submission.py.

Cells split on `# %%`. `# %% [markdown]` makes a markdown cell, with the leading
`# ` stripped from each line.

The .py is the version control artefact and the .ipynb is generated, so diffs
stay readable and the notebook JSON never has to be merged by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

SOURCE = Path(__file__).resolve().parent.parent / "notebooks" / "submission.py"
TARGET = SOURCE.with_suffix(".ipynb")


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
            cells.append({"cell_type": "markdown", "metadata": {}, "source": body.splitlines(True)})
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


def main() -> None:
    notebook = {
        "cells": build_cells(SOURCE.read_text()),
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    TARGET.write_text(json.dumps(notebook, indent=1))
    print(f"wrote {TARGET} ({len(notebook['cells'])} cells)")


if __name__ == "__main__":
    main()
