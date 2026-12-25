"""Only isolated, auditable method diagrams may accompany a masked text review."""

import pymupdf
import pytest
from PIL import Image

from p_accept.blind import render_blind_schematics


def _diagram(doc, caption, label="Encoder", *, color=(0.2, 0.6, 0.8)):
    page = doc.new_page(width=612, height=792)
    page.insert_text((80, 90), "A Study of Efficient Routing", fontsize=14)
    page.insert_text((80, 110), "Alice Smith, Example University", fontsize=10)
    page.draw_rect((90, 160, 510, 310), fill=color)
    if label:
        page.insert_text((120, 190), label, fontsize=9)
    page.insert_text((90, 330), caption, fontsize=9)
    page.insert_text((80, 370), "Abstract", fontsize=12)
    page.insert_text((80, 390), "The observed accuracy is 90.21%.", fontsize=10)
    return page


def test_first_page_and_interior_overviews_are_isolated_and_budgeted(tmp_path):
    pdf = tmp_path / "secret-source.pdf"
    with pymupdf.open() as doc:
        doc.set_metadata({"author": "Alice Smith"})
        page = _diagram(doc, "Figure 1. Training and inference.", "Encoder 1.7B")
        page.insert_text((90, 341), "The two panels are schematic.", fontsize=9)
        _diagram(doc, "Figure 2: Performance of the pipeline.", "Accuracy")
        _diagram(doc, "Fig. 3: Overview of the architecture.", "Layer 3", color=(0.8, 0.2, 0.6))
        doc.save(pdf)

    original = pdf.read_bytes()
    paths = render_blind_schematics(pdf, tmp_path / "doc_01")
    assert [path.name for path in paths] == ["page_m1.jpg", "page_m2.jpg"]
    assert pdf.read_bytes() == original
    for path, expected in zip(paths, [(51, 153, 204), (204, 51, 153)]):
        with Image.open(path) as image:
            assert 2.3 < image.width / image.height < 3
            assert image.getpixel((image.width // 2, image.height // 2)) == pytest.approx(expected, abs=3)
            assert not image.getexif()
    assert len(render_blind_schematics(pdf, tmp_path / "doc_02", max_figures=1)) == 1
    assert render_blind_schematics(pdf, tmp_path / "doc_03", max_figures=0) == []


@pytest.mark.parametrize("caption,label", [
    ("Table 1: Pipeline overview.", "Encoder"),
    ("Figure 1: An example.", "Encoder"),
    ("Figure 1: Overview and ablation.", "Encoder"),
    ("Figure 1: System architecture.", "XX"),
    ("Figure 1: System architecture.", "Encoder 93.47"),
    ("Figure 1: Architecture.", "Encoder 71%"),
    ("Figure 1: Workflow.", "Performance"),
    ("Figure 1: Overview.", "Alice Smith"),
    ("Figure 1: Overview.", "https://example.org"),
    ("Figure 1: Overview.", "ICML 2026"),
    ("Figure 1: Overview.", None),
])
def test_ambiguous_mixed_and_identifying_figures_are_withheld(tmp_path, caption, label):
    pdf = tmp_path / "draft.pdf"
    with pymupdf.open() as doc:
        doc.set_metadata({"author": "Alice Smith"})
        _diagram(doc, caption, label)
        doc.save(pdf)
    assert not render_blind_schematics(pdf, tmp_path / "doc_01")


def test_chart_axes_rasters_and_continued_result_captions_are_withheld(tmp_path):
    pdf = tmp_path / "draft.pdf"
    with pymupdf.open() as doc:
        page = _diagram(doc, "Figure 1: Pipeline overview.")
        page.draw_line((160, 190), (160, 280))
        page.draw_line((160, 280), (430, 280))
        page = _diagram(doc, "Figure 2: System architecture.")
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 128, 128), False)
        pix.clear_with(150)
        page.insert_image((310, 190, 410, 290), pixmap=pix)
        page = _diagram(doc, "Figure 3: Pipeline schematic.")
        page.insert_text((90, 341), "The second panel shows results.", fontsize=9)
        doc.save(pdf)
    assert render_blind_schematics(pdf, tmp_path / "doc_01") == []
