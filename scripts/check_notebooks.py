"""Check the published notebook catalog and local links without executing research."""
import json
import re
from pathlib import Path

if __package__:
    from .research_layout import BOOKS, TRACKS, book_id, notebook_path, report_path, top_bar
else:
    from research_layout import BOOKS, TRACKS, book_id, notebook_path, report_path, top_bar

ROOT = Path(__file__).resolve().parents[1]


def check_links(path, text):
    pattern = r'href="([^"]+)"' if path.suffix == ".html" else r'\]\(([^)]+)\)'
    for href in re.findall(pattern, text):
        if href.startswith(("https:", "http:", "mailto:", "#")):
            continue
        target = path.parent / href.split("#")[0]
        assert target.is_file(), (path, href)


def check():
    index = ROOT / "notebooks/README.md"
    guide = ROOT / "research_guide.html"
    for path in (index, guide, ROOT / "notebooks/STYLE_GUIDE.md", ROOT / "README.md",
                 ROOT / "mentions/README.md", ROOT / "combined/README.md", ROOT / "PHASE6.md"):
        check_links(path, path.read_text(encoding="utf8"))
    expected = {ROOT / notebook_path(k) for k in BOOKS}
    actual = {p for p in index.parent.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts}
    assert actual == expected, actual ^ expected
    assert len({book_id(k) for k in BOOKS}) == len(BOOKS)
    assert len({report_path(k) for k in BOOKS}) == len(BOOKS)
    for folder in {row[0] for row in BOOKS.values()}:
        names = [row[1] for row in BOOKS.values() if row[0] == folder]
        assert len({name.split("_")[0] for name in names}) == 1, folder
        for i, name in enumerate(names, start=1):
            assert re.fullmatch(fr"[a-z]+_{i:02d}_[a-z0-9]+(?:_[a-z0-9]+)*", name), name
    for key in BOOKS:
        path = ROOT / notebook_path(key)
        report = ROOT / report_path(key)
        cells = json.loads(path.read_bytes())["cells"]
        markdown = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
        html = report.read_text(encoding="utf8")
        assert book_id(key) in "".join(cells[0]["source"]), path
        assert report == path.with_suffix(".html"), report
        assert top_bar(key) in html and f'href="{path.name}"' in html, report
        assert path.name in index.read_text(encoding="utf8"), path
        assert report_path(key).as_posix() in guide.read_text(encoding="utf8"), report
        assert not any(o["output_type"] == "error" for c in cells for o in c.get("outputs", [])), path
        check_links(path, markdown)
        check_links(report, html)
    print(f"Verified {len(BOOKS)} notebooks and reports across {len(TRACKS)} tracks.")


if __name__ == "__main__":
    check()
