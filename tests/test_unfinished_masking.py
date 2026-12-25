"""Coverage, replay, CLI validation, and the boundary between the arena and receipt."""

import json

import pymupdf
import pytest

from p_accept import cli
from p_accept.unfinished import MaskingError, UnfinishedReview, result_coverage


def test_result_slots_are_scalar_and_ignore_legends_and_setup():
    text = """XX marks pending scores. XX denotes missing data.
    Table 4. WER on T12 and T15, with 3 seeds (2025).
    10.12 ± XX1
    XX / XX
    7.23 ± XX¹
    Accuracy is XX% and F1 is XX.X. ModelXXL.
    """
    assert result_coverage(text) == {"placeholders": 6, "result_slots": 8, "ratio": 0.75}
    assert result_coverage("准确率为XX%，提升了2.5%。")["ratio"] == 0.5

    setup = (
        "Section 4.2, Table 3 [42], Smith (2025). Batch size 32, 100 epochs, 3 seeds.\n"
        "Learning rate 0.001, dropout 0.2. ResNet-50 with 1,000 images of 28×28 pixels. "
        "95% CI. 7B parameters."
    )
    peer = setup + "\nAccuracy 91.5%, F1 0.86, WER 7.23 ± 0.02, gain of 2.3x, p < 0.05."
    review = UnfinishedReview(17)
    assert review.prepare("Accuracy XX%", {"r": peer})["r"] == (
        setup + "\nAccuracy XX%, F1 XX, WER XX ± XX, gain of XXx, p < XX."
    )


def test_repeated_measurements_existing_xx_and_unscorable_peer():
    review = UnfinishedReview(33)
    peers = {"a": "Accuracy 92.31%.\n\n| Model | 92.31 |", "b": "WER XX, 92.31%.", "c": "Theory."}
    masked = review.prepare("F1 XX vs 0.87.", peers)
    assert masked == {"a": "Accuracy XX%.\n\n| Model | XX |", "b": peers["b"], "c": peers["c"]}
    assert review.audit["target_ratio"] == 0.5
    assert [p["masked"] for p in review.audit["peers"]] == [2, 0, 0]
    assert review.audit["warnings"]
    assert "92.31" not in json.dumps(review.audit)
    with pytest.raises(MaskingError, match="peer text"):
        review.prepare("F1 XX", {"theory": "Proof of Theorem 5."})


def test_manual_mask_stable_across_shuffles_and_sensitive_to_seed():
    def mask(number, seed):
        review = UnfinishedReview(seed, 0.25)
        values = "\n".join(f"{n}.45" for n in range(24))
        text = f"# [Paper_{number:02d}]\n\n{values}"
        out = review.prepare("Planned experiments", {str(number): text})[str(number)]
        assert review.audit["ratio_source"] == "manual"
        assert out.count("XX") == 6
        return out.splitlines()[1:]

    assert mask(1, 42) == mask(11, 42) != mask(11, 43)


@pytest.mark.parametrize("ratio", ["0", "-0.1", "1.1", "nan", "inf"])
def test_bad_mask_ratio_is_rejected(ratio):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([
            "evaluate", "--candidate", "draft.md", "--venue", "ICML",
            "--unfinished", "--mask-ratio", ratio,
        ])


def test_disabled_and_missing_placeholders_fail_before_fetch(tmp_path, capsys):
    draft = tmp_path / "draft.md"
    draft.write_text("# A draft\n\nAbstract\nAccuracy 93.4%.\n", encoding="utf-8")
    base = ["evaluate", "--venue", "ICLR", "--candidate", str(draft)]
    assert cli.main([*base, "--mask-ratio", "0.3"]) == 2
    assert "requires --unfinished" in capsys.readouterr().err
    assert cli.main([*base, "--unfinished"]) == 2
    assert "--mask-ratio" in capsys.readouterr().err


def test_blind_preview_seals_audit_and_preserves_sources(tmp_path):
    draft = tmp_path / "draft.md"
    draft.write_text("# Manuscript\n\nAbstract\nAccuracy XX% vs 71.4%.\n", encoding="utf-8")
    refs = tmp_path / "refs"
    refs.mkdir()
    path = refs / "original.pdf"
    with pymupdf.open() as doc:
        doc.new_page().insert_text((72, 110), "Abstract\nAccuracy 83.1% vs 81.6%.")
        doc.save(path)
    before = path.read_bytes(), draft.read_bytes()
    arena = tmp_path / "arena"
    argv = ["blind", "--candidate", str(draft), "--refs-dir", str(refs), "--out-dir", str(arena)]
    for extra in ([], ["--unfinished"]):
        assert cli.main(argv + extra) == 0
        manifest = json.loads((tmp_path / "arena_sealed/sealed_manifest.json").read_text())
        assert ("unfinished" in manifest) == bool(extra)
        if extra:
            assert manifest["unfinished"]["target_ratio"] == 0.5
        for key, meta in manifest["key_map"].items():
            text = (arena / f"{key}.md").read_text()
            assert "target_ratio" not in text and "original.pdf" not in text
            if meta["is_candidate"]:
                assert "XX% vs 71.4%" in text
            else:
                assert text.count("XX%") == int(bool(extra))
                assert meta["char_count"] == len(text)
    assert (path.read_bytes(), draft.read_bytes()) == before
