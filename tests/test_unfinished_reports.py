"""Counterfactual reports must never fall back to a finished-paper prediction."""

from types import SimpleNamespace

import pymupdf
import pytest

from p_accept import pdf_report
from p_accept.report import format_report_markdown


@pytest.fixture
def report():
    return {
        "candidate_title": "Draft <for review>",
        "venue": "ICML",
        "year": 2027,
        "ranking": {
            "model": "host:test",
            "k_refs": 2,
            "n_permutations": 1,
            "dim_percentiles": {"overall": 0.5, "experiments": 1.0},
            "dim_mean_ranks": {"overall": 2, "experiments": 1},
            "candidate_rationales": ["Unverified improvement."],
        },
        "dossier": {
            "paper_core_claim": "Lower error under matched supervision.",
            "key_weaknesses_and_gaps": ["Run the missing control."],
        },
        "pairwise": {"anchor_details": [{"ref_key": "one", "outcome": "WIN", "verdict_reason": "Stronger design."}]},
        "calibration": {"status": "not_calibrated", "reason": "unfinished"},
        "protocol_audit": {
            "status_label": "UNFINISHED",
            "token_mode": "save",
            "vision": True,
            "sanity_check": {"status": "warn", "summary": "Low concordance."},
            "unfinished": {
                "target_ratio": 0.25, "ratio_source": "auto", "seed": 123,
                "schematics": {"candidate": 1, "peers": 3},
                "candidate": {"result_slots": 8, "placeholders": 2, "ratio": 0.25},
                "peers": [
                    {"paper_id": "one", "result_slots": 4, "placeholders": 0, "masked": 1, "ratio": 0.25},
                    {"paper_id": "two", "result_slots": 0, "placeholders": 0, "masked": 0, "ratio": 0},
                ],
                "warnings": ["No results detected for one peer."],
            },
        },
    }


def test_unfinished_markdown(report):
    output = format_report_markdown(
        report["candidate_title"], report["venue"], SimpleNamespace(**report["ranking"]),
        report["calibration"], report["dossier"], pairwise_res=SimpleNamespace(**report["pairwise"]),
        protocol_audit=report["protocol_audit"],
    )
    for s in ("Unfinished", "hypotheses", "25.0%", "2/8", "0 + 1", "WARN", "Stronger design.",
              "No results detected", "Run the missing control.", "Experiments", "50.0%", "overview"):
        assert s in output
    assert "Accept)" not in output and "90% CI" not in output


def test_missing_receipt_cannot_fall_back_to_probability(report):
    del report["protocol_audit"]
    with pytest.raises(ValueError, match="masking audit"):
        pdf_report.build_report_html(report)


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_unfinished_pdf_and_html(report, lang, tmp_path, monkeypatch):
    def no_calibration(*args, **kwargs):
        pytest.fail("Unfinished comparisons must never infer an acceptance probability")

    monkeypatch.setattr(pdf_report, "_calibrated_metrics", no_calibration)
    report["dossier"]["key_weaknesses_and_gaps"].append("WW" * 90 + " 需要更多验证。" * 90)
    html = pdf_report.build_report_html(report, lang=lang)
    assert "Draft &lt;for review&gt;" in html
    out = tmp_path / "unfinished.pdf"
    pdf_report.render_report_pdf(report, out, lang=lang, engine="matplotlib")
    with pymupdf.open(out) as doc:
        assert len(doc) >= 2
        text = "\n".join(page.get_text() for page in doc)
        for page in doc:
            for block in page.get_text("dict")["blocks"]:
                assert pymupdf.Rect(block["bbox"]) in page.rect
    for result in (html, text):
        for s in ("未完稿" if lang == "zh" else "Unfinished", "2/8", "25.0%", "50.0%", "Stronger design.",
                  "Run the missing control.", "No results detected", "WARN"):
            assert s in result
        for s in ("Acceptance Probability", "ACCEPTANCE PROBABILITY", "90% CI", "Strong Accept", "强烈推荐"):
            assert s not in result
