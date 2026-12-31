# RSNA Knee Abnormality Detection: notes for Claude Code

Read this before doing any work in this repo.

## The standing rule: the build guide is kept current, always

The owner is new to both AI and radiology and is using this project to learn.
The goal is that they can **defend** every part of the build, not just describe
it. So understanding is maintained alongside the code, never after it.

1. **`docs/UNDERSTANDING_THE_BUILD.md` is the source of truth** for
   understanding the build: the medicine, the machine learning, every pipeline
   decision with the alternative it beat, results, and every mistake with its
   lesson.
2. **`docs/knee-build-guide.html` mirrors it** as a web page with diagrams,
   published privately at https://claude.ai/artifact/HmarDaAwfMEV1Er7tae5zj.
   It never says anything the Markdown does not. It is also live on Vercel
   at https://rsna-knee-abnormality-detection-gui.vercel.app/ behind a password (`docs/vercel.json` + `docs/middleware.js`; login in the
   Vercel project's Environment Variables). Vercel redeploys it on every push
   to `main`, so committing the HTML is what updates that site. Never remove the
   password gate without the owner deciding to (Chapter 23).
3. **Every change updates both, in the same piece of work as the change
   itself.** A new script, a changed setting, a new result from a Kaggle run,
   a bug found, a hypothesis tested: write it into the Markdown first, then
   reflect it in the HTML, then bump the `Last updated` date in both.
4. **Republish the page** after editing the HTML, to the same URL (pass the URL
   above as `url` from a new session; read it first).
5. `tests/test_docs_in_sync.py` fails if the two disagree on chapters, titles,
   order or date. It checks structure only, so matching content is still your
   job.

6. **`docs/EXPERIMENTS.md` gets a row for every result**, the day it arrives,
   failures included: what changed, the script versions, and the numbers. It is
   the raw material for a journal paper, so nothing unrecorded counts.

What goes where inside the guide: a result goes in its stage chapter and in
Chapter 18 (Status); a mistake goes in Chapter 17's table with its lesson; a new
idea goes in Chapter 19; a new term goes in the glossary. Mark estimates and
judgement calls as such, and give counts beside rates.

## How the owner works

- **Kaggle only.** 569 GB of data; nothing is downloaded. Code is copied from
  github.dev and pasted into Kaggle.
- **One notebook = one cell = one self-contained `.py` script.** Never chain
  cells. To update a notebook, the whole cell is replaced.
- **Every script prints `SCRIPT_VERSION` first.** Bump it whenever a script
  changes, so a stale copy is visible in the output.
- **Beginner-friendly explanations**, assuming nothing, naming the rejected
  alternative. Correct the owner's logic and help sharpen their prompts.
- **Trial first** (small `LIMIT`, or stop after epoch 0), then Save Version,
  then Save & Run All.

## Engineering conventions

- `kaggle/` holds the live pipeline. `src/`, `notebooks/` and `resources/` are
  an earlier library (the language-model label reader there was never run).
- Shared code blocks (`# ==== SHARED BLOCK: volume` / `model`) are pasted into
  two scripts and must stay identical; tests enforce it.
- The 58 expert-labelled studies are **never** trained on and **never** used to
  choose a checkpoint. They are only measured against.
- Run `.venv/bin/python -m pytest -q` before every commit. Tests use synthetic
  DICOMs only.
- Commit to `main` with multi-line messages explaining what changed and why.

## The research goal and protecting the work

The owner intends to write this up for a peer-reviewed radiology or clinical AI
journal. So: evaluate honestly (the 58 are a development panel, not an
independent test; give confidence intervals), prefer open models for
reproducibility, and keep the experiment ledger complete. The GitHub repo is
public, all rights reserved. Nothing goes on Kaggle (no public notebook, no
forum code) without the owner deciding to: code posted there during the
competition became open-source licensed under rule 3.6. Do not build
the entry by forking public notebooks; reading them to learn is fine, and
anything borrowed is attributed. See `COPYRIGHT.md` and guide Chapter 23.

## Rules that must not be broken

- **The repo is public** (the competition ended in October 2026): treat every
  commit as published, and check it before pushing.
- **No competition data in git**: no DICOMs, report text, study or series IDs, or
  data rows (rule 2.4.b). Examples and test fixtures are invented, never copied.
- The submission notebook must run with **Internet off**.
