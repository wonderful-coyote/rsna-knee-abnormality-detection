"""The build guide exists twice: docs/UNDERSTANDING_THE_BUILD.md (the source
of truth) and docs/knee-build-guide.html (the published web version).

Standing rule: every change to the build updates the Markdown first and the
web page in the same piece of work. Two copies of the truth eventually
disagree - the page had already drifted on three chapter titles by the time
this test was written - so this test fails the moment they do.

It checks structure, not every sentence: same chapters, same titles, same
order, and the same "Last updated" date. Bumping the date in one file and not
the other is the usual sign that only one was edited.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
MARKDOWN = DOCS / "UNDERSTANDING_THE_BUILD.md"
PAGE = DOCS / "knee-build-guide.html"


def markdown_chapters():
    return [(int(n), title.strip())
            for n, title in re.findall(r"^## Chapter (\d+)\. (.+)$", MARKDOWN.read_text(), re.M)]


def page_chapters():
    found = re.findall(r'<h2 class="ch-title"><span class="n">(\d+)</span>(.+?)</h2>',
                       PAGE.read_text())
    return [(int(n), html.unescape(re.sub(r"<[^>]+>", "", title)).strip()) for n, title in found]


def test_both_versions_exist():
    assert MARKDOWN.exists() and PAGE.exists()


def test_same_chapters_same_titles_same_order():
    md, page = markdown_chapters(), page_chapters()
    assert md, "no '## Chapter N. Title' headings found in the Markdown"
    assert md == page, (
        "The web page no longer mirrors the Markdown. Update the page to match: "
        + str([(a, b) for a, b in zip(md, page) if a != b] or (len(md), len(page))))


def test_chapters_are_numbered_without_gaps():
    numbers = [n for n, _ in markdown_chapters()]
    assert numbers == list(range(1, len(numbers) + 1))


def test_every_chapter_is_in_the_page_contents():
    text = PAGE.read_text()
    for n, _ in page_chapters():
        assert f'href="#c{n}"' in text and f'id="c{n}"' in text, f"chapter {n} missing from contents"


def test_same_last_updated_date():
    md = re.search(r"Last updated:?\**\s*(\d{4}-\d{2}-\d{2})", MARKDOWN.read_text())
    page = re.search(r"Last updated:?\s*(\d{4}-\d{2}-\d{2})", PAGE.read_text())
    assert md and page, "both files need a 'Last updated YYYY-MM-DD' line"
    assert md.group(1) == page.group(1), (
        f"Markdown says {md.group(1)}, web page says {page.group(1)}: one was edited without the other")
