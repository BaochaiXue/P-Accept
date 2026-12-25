"""Unfinished reports show only a recorded, clearly qualified Stage D probability."""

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
        "calibration": {
            "status": "reference_only", "reference_only": True, "reason": "unfinished",
            "p_accept": 0.643, "p_single_shot": 0.487, "ci_low": 0.44, "ci_high": 0.82,
        },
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


def _markdown(report):
    return format_report_markdown(
        report["candidate_title"], report["venue"], SimpleNamespace(**report["ranking"]),
        report["calibration"], report["dossier"], pairwise_res=SimpleNamespace(**report["pairwise"]),
        protocol_audit=report.get("protocol_audit"),
    )


def test_unfinished_markdown(report):
    output = _markdown(report)
    for s in ("Unfinished", "hypotheses", "25.0%", "2/8", "0 + 1", "WARN", "Stronger design.",
              "No results detected", "Run the missing control.", "Experiments", "50.0%", "overview"):
        assert s in output
    assert "P(Accept) 64.3% · For reference only · not calibrated for unfinished drafts" in output
    assert "48.7%" not in output and "90% CI" not in output


@pytest.mark.parametrize("probability", [0.0, None])
def test_zero_probability_and_legacy_report(report, probability, tmp_path):
    if probability is None:
        report["calibration"] = {"status": "not_calibrated", "reason": "unfinished"}
    else:
        report["calibration"]["p_accept"] = probability
    out = tmp_path / "draft.pdf"
    pdf_report.render_report_pdf(report, out, engine="matplotlib")
    with pymupdf.open(out) as doc:
        first_page = doc[0].get_text()
    for result in (_markdown(report), pdf_report.build_report_html(report), first_page):
        if probability is None:
            assert "P(Accept)" not in result and "For reference only" not in result
        else:
            assert "P(Accept) 0.0% · For reference only" in result


@pytest.mark.parametrize("marker", [{"reason": "unfinished"}, {"reference_only": True}, {"status": "reference_only"}])
def test_missing_receipt_cannot_fall_back_to_probability(report, marker):
    del report["protocol_audit"]
    report["calibration"] = {**marker, "p_accept": 0.643}
    with pytest.raises(ValueError, match="masking audit"):
        pdf_report.build_report_html(report)
    with pytest.raises(ValueError, match="masking audit"):
        _markdown(report)


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_unfinished_pdf_and_html(report, lang, tmp_path, monkeypatch):
    def no_calibration(*args, **kwargs):
        pytest.fail("Unfinished comparisons must use the recorded value without inferring an acceptance tier")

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
        reference = ("录用概率 64.3% · 仅供参考，未针对未完稿校准" if lang == "zh" else
                     "P(Accept) 64.3% · For reference only · not calibrated for unfinished drafts")
        assert reference in result
        for s in ("未完稿" if lang == "zh" else "Unfinished", "2/8", "25.0%", "50.0%", "Stronger design.",
                  "Run the missing control.", "No results detected", "WARN"):
            assert s in result
        for s in ("48.7%", "90% CI", "Strong Accept", "强烈推荐", "Stage 2", "第二阶段"):
            assert s not in result
