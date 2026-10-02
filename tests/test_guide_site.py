"""The build guide is served from Vercel behind a password (docs/vercel.json and
docs/middleware.js). These tests check the two things that would quietly go
wrong:

1. The build step copies the guide to index.html and publishes nothing else
   (not the Markdown, not the experiment ledger).
2. The password gate refuses everyone without the right login, and refuses
   everyone when the password was never set (it fails closed, not open).

The gate is JavaScript, so its tests run it under Node; they are skipped on a
machine without Node.
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parent.parent / "docs"
CONFIG = json.loads((DOCS / "vercel.json").read_text())


def test_build_publishes_only_the_guide(tmp_path):
    for name in ("knee-build-guide.html", "vercel-head.html", "UNDERSTANDING_THE_BUILD.md", "EXPERIMENTS.md"):
        shutil.copy(DOCS / name, tmp_path / name)
    subprocess.run(CONFIG["buildCommand"], shell=True, check=True, cwd=tmp_path)
    out = tmp_path / CONFIG["outputDirectory"]
    assert sorted(p.name for p in out.iterdir()) == ["index.html"]
    assert (out / "index.html").read_bytes() == ((DOCS / "vercel-head.html").read_bytes()
                                                 + (DOCS / "knee-build-guide.html").read_bytes())


def test_the_vercel_page_tells_phones_their_real_width():
    """claude.ai wraps the page in a head with a viewport tag; Vercel serves the
    file as it is. Without the tag a phone lays the page out 980 px wide and
    shrinks it, leaving a blank band down the right (seen on the owner's phone,
    2 Oct). The build prepends the same head."""
    head = (DOCS / "vercel-head.html").read_text()
    assert head.startswith("<!doctype html>")
    assert '<meta name="viewport" content="width=device-width, initial-scale=1' in head
    assert '<meta charset="utf-8">' in head


def test_every_response_asks_search_engines_to_stay_away():
    headers = {h["key"]: h["value"] for rule in CONFIG["headers"] for h in rule["headers"]}
    assert "noindex" in headers["X-Robots-Tag"]


RUNNER = """
import middleware from "./middleware.mjs";
const cases = JSON.parse(process.argv[2]);
const results = [];
for (const c of cases) {
  for (const k of ["GUIDE_USER", "GUIDE_PASSWORD"]) delete process.env[k];
  Object.assign(process.env, c.env);
  const headers = c.auth ? { authorization: c.auth } : {};
  const r = middleware(new Request("https://example.test/", { headers }));
  results.push(r === undefined ? "PASS" : r.status + " " + (r.headers.get("www-authenticate") ? "prompt" : ""));
}
console.log(JSON.stringify(results));
"""


def basic(user, password):
    return "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode()


@pytest.mark.skipif(shutil.which("node") is None, reason="Node is not installed")
def test_password_gate(tmp_path):
    shutil.copy(DOCS / "middleware.js", tmp_path / "middleware.mjs")
    (tmp_path / "run.mjs").write_text(RUNNER)
    env = {"GUIDE_USER": "isaac", "GUIDE_PASSWORD": "knee:2026"}
    cases = [
        {"env": {}, "auth": basic("isaac", "knee:2026")},        # never configured
        {"env": env, "auth": None},                               # no login yet
        {"env": env, "auth": basic("isaac", "wrong")},            # wrong password
        {"env": env, "auth": basic("someone", "knee:2026")},      # wrong user
        {"env": env, "auth": "Basic !!!not-base64!!!"},           # garbage
        {"env": env, "auth": "Bearer knee:2026"},                 # wrong scheme
        {"env": env, "auth": basic("isaac", "knee:2026")},        # correct, ":" in password
    ]
    out = subprocess.run(["node", "run.mjs", json.dumps(cases)], cwd=tmp_path,
                         capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == ["503 ", "401 prompt", "401 prompt", "401 prompt",
                               "401 prompt", "401 prompt", "PASS"]


def test_one_chapter_per_page_with_a_menu_and_previous_next():
    """The page reads one chapter at a time (owner's request, 2 Oct): a menu
    button opens the contents, and every page ends in Previous / Next. The
    paging is done in the page's own script, so it is checked here by its
    parts; the old "Contents" dropdown must not come back."""
    page = (DOCS / "knee-build-guide.html").read_text()
    assert 'id="tocd"' not in page and "<details" not in page.split("<main")[0]
    assert 'id="menu-btn"' in page and 'aria-controls="toc"' in page and 'aria-expanded="false"' in page
    assert '<nav class="toc" id="toc"' in page and 'id="menu-close"' in page
    assert '<nav class="pager" id="pager"' in page
    assert '"Previous"' in page and '"Next"' in page and 'addEventListener("hashchange", route)' in page
    assert "[hidden]{display:none!important}" in page      # the Vercel copy has no reset of its own
    # without JavaScript the whole guide stays readable
    assert "<noscript><style>.toc{position:static" in page
