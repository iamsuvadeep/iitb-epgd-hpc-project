"""P8-AC3: report.md -> one self-contained HTML file (figures embedded), PDF page counts (informational)."""

import base64

import pytest

from llmserve import report_build as rb

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9"
                       "awAAAABJRU5ErkJggg==")


def write_report(tmp_path, body: str):
    (tmp_path / "figures").mkdir()
    (tmp_path / "figures" / "F5.png").write_bytes(PNG)
    md = tmp_path / "report.md"
    md.write_text(body, encoding="utf-8")
    return md


def test_html_embeds_figures_and_renders_tables(tmp_path):
    md = write_report(tmp_path, "# Title\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n![F5](figures/F5.png)\n")
    html = rb.to_html(md)
    assert "<table>" in html and "<td>1</td>" in html
    assert 'src="data:image/png;base64,' in html
    assert "figures/F5.png" not in html  # nothing left to fetch: the file stands alone
    assert "<title>Title</title>" in html


def test_missing_figure_is_an_error(tmp_path):
    md = write_report(tmp_path, "# T\n\n![x](figures/nope.png)\n")
    with pytest.raises(FileNotFoundError, match="nope.png"):
        rb.to_html(md)


def test_main_text_is_everything_before_the_appendix_marker(tmp_path):
    text = f"# T\n\nmain words here\n\n{rb.APPENDIX_MARKER}\n\n# Appendix\n\nmore\n"
    main, full = rb.split_main(text)
    assert "main words here" in main and "Appendix" not in main
    assert full == text
    assert rb.split_main("# T\n\nno marker\n")[0] == "# T\n\nno marker\n"


def test_pdf_page_count_counts_page_objects_not_the_pages_tree():
    pdf = b"%PDF-1.4\n1 0 obj << /Type /Pages /Count 2 >>\n2 0 obj << /Type /Page >>\n3 0 obj <</Type/Page>>\n"
    assert rb.pdf_pages(pdf) == 2


def test_word_count_ignores_markup_tables_and_comments():
    assert rb.word_count("# Head\n\nOne two `three`.\n\n<!-- hidden words -->\n| x | y |\n|---|---|\n") == 4
