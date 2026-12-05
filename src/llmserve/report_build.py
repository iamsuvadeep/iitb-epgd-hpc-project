"""Report build (P8-AC3, SPEC 9.4): ``report/report.md`` -> ``report/report.html``, one self-contained file with every
figure embedded (base64), plus ``report/report.pdf`` printed by headless Chrome when it is installed.

Run it with ``make report`` (or ``python report/build.py``). It also prints the report's size, for information
(SPEC 9.4 no longer sets a page limit): the main text is everything before ``APPENDIX_MARKER``; its page count
comes from a second PDF of the main text alone (same stylesheet), and its word count is printed whether or not
Chrome exists. The numbers go to ``report/build-info.json``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

APPENDIX_MARKER = "<!-- appendix -->"
CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "google-chrome", "chromium", "chromium-browser",
]

CSS = """
:root { --ink: #1b1b1a; --ink2: #52514e; --rule: #d9d8d3; --surface: #ffffff; --tint: #f4f3ef; }
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
html { background: var(--surface); }
body { font: 10pt/1.42 "Charter", "Georgia", serif; color: var(--ink); background: var(--surface);
       max-width: 178mm; margin: 0 auto; padding: 0 16px; }
h1 { font-size: 17pt; line-height: 1.2; margin: 0 0 4pt; }
h2 { font-size: 12.5pt; margin: 14pt 0 4pt; border-bottom: 1px solid var(--rule); padding-bottom: 2pt; }
h3 { font-size: 10.5pt; margin: 10pt 0 3pt; }
p, li { margin: 3pt 0; }
ul, ol { padding-left: 16pt; margin: 3pt 0; }
code { font: 8.6pt/1.3 "Menlo", "Consolas", monospace; background: var(--tint); padding: 0 2px;
       overflow-wrap: anywhere; }
pre { background: var(--tint); padding: 5pt 7pt; overflow-x: auto; }
pre code { padding: 0; }
table { border-collapse: collapse; font-size: 8.4pt; margin: 5pt 0 7pt; width: 100%; }
th, td { border-bottom: 1px solid var(--rule); padding: 2pt 4pt; text-align: left; vertical-align: top; }
th { border-bottom: 1.5px solid var(--ink2); }
img { max-width: 100%; display: block; margin: 5pt auto 2pt; }
p.caption, em.caption { font-size: 8.4pt; color: var(--ink2); }
blockquote { margin: 5pt 0; padding: 2pt 9pt; border-left: 3px solid var(--rule); color: var(--ink2); }
.appendix { break-before: page; }
@media print { h2, h3 { break-after: avoid; } img, table, tr { break-inside: avoid; } }
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) { --ink: #ecebe7; --ink2: #b4b2ab; --rule: #45443f; --surface: #1c1c1b;
                                    --tint: #2a2a28; }
}
@media print {
  :root, :root:not([data-theme="light"]) { --ink: #1b1b1a; --ink2: #52514e; --rule: #d9d8d3; --surface: #ffffff;
                                           --tint: #f4f3ef; }
}
"""


def split_main(text: str) -> tuple[str, str]:
    """(main text, full text): the main text is everything before ``APPENDIX_MARKER`` (all of it if absent)."""
    i = text.find(APPENDIX_MARKER)
    return (text if i < 0 else text[:i]), text


def word_count(md_text: str) -> int:
    """Words of prose: HTML comments, table rows, headings' ``#`` and inline-code backticks are not counted."""
    t = re.sub(r"<!--.*?-->", " ", md_text, flags=re.S)
    lines = [ln for ln in t.splitlines() if not ln.lstrip().startswith("|")]
    t = re.sub(r"[#`*_>\[\]()!|]", " ", "\n".join(lines))
    return len(re.findall(r"[^\s]*\w[^\s]*", t))


def pdf_pages(pdf: bytes) -> int:
    """Number of page objects (``/Type /Page``, not the ``/Pages`` tree) in an uncompressed-object-header PDF."""
    return len(re.findall(rb"/Type\s*/Page(?![a-zA-Z])", pdf))


def _embed(html: str, base: Path) -> str:
    def repl(m):
        src = m.group(1)
        if src.startswith("data:") or re.match(r"^[a-z]+://", src):
            return m.group(0)
        f = (base / src).resolve()
        if not f.exists():
            raise FileNotFoundError(f"figure not found: {src} (run `make figures` first)")
        mime = {"png": "image/png", "svg": "image/svg+xml", "jpg": "image/jpeg"}.get(f.suffix[1:].lower(), "image/png")
        return f'src="data:{mime};base64,{base64.b64encode(f.read_bytes()).decode()}"'

    return re.sub(r'src="([^"]+)"', repl, html)


def to_html(md_path: Path, text: str | None = None) -> str:
    import markdown

    text = md_path.read_text(encoding="utf-8") if text is None else text
    main, _ = split_main(text)
    if APPENDIX_MARKER in text:
        text = text.replace(APPENDIX_MARKER, '<div class="appendix"></div>', 1)
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "attr_list", "md_in_html", "sane_lists"])
    body = _embed(body, md_path.parent)
    m = re.search(r"^#\s+(.+)$", main, re.M)
    title = re.sub(r"[`*]", "", m.group(1)).strip() if m else "Report"
    return (f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{title}</title><style>{CSS}</style></head><body>\n{body}\n</body></html>\n")


def find_chrome() -> str | None:
    for c in CHROME_CANDIDATES:
        if Path(c).exists() or shutil.which(c):
            return c if Path(c).exists() else shutil.which(c)
    return None


def print_pdf(chrome: str, html_file: Path, pdf_file: Path) -> bytes:
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={prof}", f"--print-to-pdf={pdf_file}", html_file.resolve().as_uri()],
                       check=True, capture_output=True, timeout=180)
    return pdf_file.read_bytes()


def build(report_dir: Path, pdf: bool = True) -> dict:
    md = report_dir / "report.md"
    text = md.read_text(encoding="utf-8")
    main, _ = split_main(text)
    out_html = report_dir / "report.html"
    out_html.write_text(to_html(md, text), encoding="utf-8")
    info = {"source": "report/report.md", "source_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "html": "report/report.html", "html_bytes": out_html.stat().st_size,
            "main_text_words": word_count(main), "figures": sorted(set(re.findall(r"figures/[\w.\-]+\.png", text))),
            "pdf": None, "pdf_pages_total": None, "pdf_pages_main_text": None, "chrome": None}
    chrome = find_chrome() if pdf else None
    if chrome:
        info["chrome"] = Path(chrome).name
        info["pdf_pages_total"] = pdf_pages(print_pdf(chrome, out_html, report_dir / "report.pdf"))
        info["pdf"] = "report/report.pdf"
        with tempfile.TemporaryDirectory() as tmp:
            h = Path(tmp) / "main.html"
            h.write_text(to_html(md, main), encoding="utf-8")
            info["pdf_pages_main_text"] = pdf_pages(print_pdf(chrome, h, Path(tmp) / "main.pdf"))
    (report_dir / "build-info.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    report_dir = Path(argv[0]) if argv and not argv[0].startswith("-") else Path("report")
    info = build(report_dir, pdf="--no-pdf" not in argv)
    print(f"wrote {info['html']} ({info['html_bytes'] / 1e6:.2f} MB, {len(info['figures'])} figures embedded)")
    print(f"main text: {info['main_text_words']} words", end="")
    if info["pdf"]:
        print(f"; PDF {info['pdf']}: {info['pdf_pages_total']} pages, main text {info['pdf_pages_main_text']} pages "
              f"(informational; SPEC 9.4 sets no page limit)")
    else:
        print("; no PDF (headless Chrome not found or --no-pdf): open the HTML and print it to PDF")
    return 0


if __name__ == "__main__":
    sys.exit(main())
