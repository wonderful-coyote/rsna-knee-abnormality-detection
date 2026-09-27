# =============================================================================
# 05 CHECK LATERALITY  -  diagnostic, one self-contained script
#
# Paste the WHOLE thing into ONE cell of a scratch notebook and run.
# Kaggle settings:  CPU,  Internet off,
#   + Add Input -> the competition
#   + Add Input -> Your Work -> preprocess_images     (its cache_index.csv)
# Runtime: well under a minute. It reads two CSV files and no images.
#
# WHY THIS EXISTS
# Every model since T1 mirrors LEFT knees so they look like right ones. The side
# comes from a written tag when there is one, otherwise from WHERE the knee sits
# (the sign of its x coordinate). We checked that position rule against the
# written side: 98.8% agreement. But that check could only use studies that HAVE
# a written side, and those are exactly the studies that do not need the rule.
# Another team (public repo) found that at the untagged sites x does not encode
# the side, so the rule there is close to a guess. If so, many knees are
# mirrored the wrong way and medial/lateral findings are partly scrambled.
#
# This measures the rule WHERE IT IS USED, with an independent answer key: the
# side the radiology report states ("right knee", "rodilla izquierda",
# "sag diz", "Knie links"). The same key is first checked on the tagged studies,
# where the answer is known, so we know how far to trust it.
#
# It prints counts only. No report text is shown or saved.
# =============================================================================
SCRIPT_VERSION = "05_check_laterality.py  v1  (2026-09-27)"

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

INPUT_ROOT = Path(os.environ.get("KNEE_INPUT_ROOT", "/kaggle/input"))
ID = "StudyInstanceUID"
print(SCRIPT_VERSION)


def find_file(name, max_depth=6):
    """Shallowest folders first, never into the DICOM folders."""
    level = [INPUT_ROOT]
    for _ in range(max_depth):
        deeper = []
        for folder in sorted(level):
            try:
                entries = sorted(os.scandir(folder), key=lambda e: e.name)
            except OSError:
                continue
            for entry in entries:
                if entry.name == name and entry.is_file():
                    return Path(entry.path)
            deeper += [Path(e.path) for e in entries
                       if e.is_dir() and e.name not in ("train_series", "test_series")]
        level = deeper
    raise FileNotFoundError(f"{name} not found: attach the competition and preprocess_images.")


# Side words in the report languages we have seen. Whole words only, so "bright"
# is not "right". Turkish is written with its accent here ("sağ"), because
# unaccented "sag" also means sagittal. A report counts only if it names ONE side.
SIDE_WORDS = {
    "R": ["right", "rechts", "rechte", "rechter", "rechten", "rechtes", "derecha", "derecho",
          "droit", "droite", "destro", "destra", "direito", "direita", "rechterknie",
          "prawe", "prawy", "prawego", "prawa", "desno", "desni", "desnog", "höger", "hoger",
          "sağ", "δεξί", "δεξιό", "δεξιού", "δεξιά"],
    "L": ["left", "links", "linke", "linker", "linken", "linkes", "izquierda", "izquierdo",
          "gauche", "sinistro", "sinistra", "esquerdo", "esquerda", "linkerknie",
          "lewe", "lewy", "lewego", "lewa", "lijevo", "lijevi", "lijevog", "vänster", "vanster",
          "sol", "αριστερό", "αριστερού", "αριστερά", "αριστερο"],
}
PATTERN = {side: re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, words)) + r")(?!\w)")
           for side, words in SIDE_WORDS.items()}


def report_side(text):
    if not isinstance(text, str):
        return "U"
    lower = text.lower()
    found = {side for side, pattern in PATTERN.items() if pattern.search(lower)}
    return found.pop() if len(found) == 1 else "U"


train = pd.read_csv(find_file("train.csv"), dtype={ID: str})
index = pd.read_csv(find_file("cache_index.csv"), dtype={ID: str})
table = index.merge(train[[ID, "Report"]], on=ID, how="left")
table["report_side"] = table["Report"].map(report_side)
table["group"] = np.where(table["laterality_source"].isin(["Laterality", "ImageLaterality",
                                                            "FrameLaterality"]), "tag",
                          table["laterality_source"])
print(f"{len(table)} studies; the report names exactly one side in "
      f"{(table['report_side'] != 'U').sum()} ({(table['report_side'] != 'U').mean():.0%})\n")


def agreement(rows, column):
    both = rows[rows[column].isin(["R", "L"]) & rows["report_side"].isin(["R", "L"])]
    if len(both) == 0:
        return 0, float("nan")
    return len(both), float((both[column] == both["report_side"]).mean())


print(f"{'side decided by':16} {'studies':>8} {'our R':>7} {'our L':>7} {'report R:L':>11}"
      f" {'checked':>8} {'agree':>7}")
for group, rows in table.groupby("group"):
    n_checked, agree = agreement(rows, "laterality")
    report = rows["report_side"].value_counts()
    ours = rows["laterality"].value_counts()
    print(f"{group:16} {len(rows):>8} {ours.get('R', 0):>7} {ours.get('L', 0):>7}"
          f" {report.get('R', 0):>5}:{report.get('L', 0):<5} {n_checked:>8}"
          + (f" {agree:>7.1%}" if n_checked else "       -"))

tagged = table[table["group"] == "tag"]
n_key, key_agree = agreement(tagged, "laterality")
print(f"\nAnswer-key check: on tagged studies the report agrees with the tag on"
      f" {key_agree:.1%} of {n_key}." if n_key else "\nNo tagged study has a report side.")

position = table[table["group"] == "position"].copy()
if len(position):
    position["distance"] = position["centre_x"].abs()
    print("\nThe position rule, by how far the knee sits from x = 0:")
    for low, high in ((20, 50), (50, 100), (100, 1e9)):
        band = position[(position["distance"] >= low) & (position["distance"] < high)]
        n_checked, agree = agreement(band, "laterality")
        label = f"{low}-{high:.0f} mm" if high < 1e9 else f"over {low} mm"
        print(f"  {label:12} {len(band):>6} studies  checked {n_checked:>5}"
              + (f"  agree {agree:.1%}" if n_checked else ""))
    n_checked, agree = agreement(position, "laterality")
    if n_checked:
        wrong = (1 - agree) * len(position)
        print(f"\nPosition rule where it is USED: agrees with the report on {agree:.1%}"
              f" of {n_checked} checkable studies.")
        print(f"If that holds for all {len(position)} position-decided studies, about"
              f" {wrong:.0f} knees ({wrong / len(table):.1%} of all) are mirrored the wrong way.")
        if agree >= 0.95:
            print("VERDICT: the rule holds where it is used. Mirroring is not the problem.")
        elif agree >= 0.80:
            print("VERDICT: partly wrong. Mirror only knees with a WRITTEN side, or test no mirroring.")
        else:
            print("VERDICT: close to a guess. Mirroring by position scrambles medial and lateral:"
                  " stop mirroring position-decided knees.")

print("""
How to read this: 'agree' compares our side with the side the report states.
The tagged row shows how good the report is as an answer key (earlier: 97-99%).
The position row is the number that was never measured. Paste the output back.
""")
