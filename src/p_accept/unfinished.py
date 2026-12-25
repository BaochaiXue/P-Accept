"""Match missing quantitative evidence in blinded draft comparisons.

Counts refer to scalar occurrences in the visible text, never to experiments.
The audit and the original values stay outside the reviewer context.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any


class MaskingError(ValueError):
    """The requested comparison cannot be prepared from the visible text."""


def probability_notice(*, zh: bool = False) -> str:
    """Keep the same qualification next to the estimate in every report."""
    if zh:
        return "仅供参考，未针对未完稿校准"
    return "For reference only · not calibrated for unfinished drafts"


def is_unfinished_report(
    calibration: dict[str, Any], audit: dict[str, Any] | None, review_mode: str | None = None,
) -> bool:
    """Recognize both legacy rank-only reports and new draft estimates."""
    return (
        review_mode == "unfinished"
        or isinstance((audit or {}).get("unfinished"), dict)
        or calibration.get("reason") == "unfinished"
        or calibration.get("reference_only") is True
        or calibration.get("status") == "reference_only"
    )


# PDF extraction can attach a superscript seed count to XX (e.g. "8.58 ± XX1").
# Exclude embedded strings and explanatory legends.
_PENDING = re.compile(
    r"(?<![a-zA-Z0-9_])X{2,}(?:\.X+)?(?:[¹²³⁴⁵⁶⁷⁸⁹]|[1-9]|x)?(?![a-zA-Z0-9_])"
    r"(?!\s+(?:marks?|denotes?|indicates?|represents?|means?|stands? for)\b)"
)
_NUMBER = re.compile(
    r"(?<![a-zA-Z0-9_.])(?<!\d,)(?<![a-zA-Z]-)[-+−]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?"
    r"(?:(?![a-zA-Z0-9_]|\.\d|,\d{3}\b)|(?=[xX]\b))"
)
_METRIC = re.compile(
    r"\b(?:accuracy|acc|error|wer|cer|bleu|rouge|meteor|perplexity|f1|precision|recall|"
    r"[a-z]*auc|ap|map|iou|miou|dice|psnr|ssim|fid|mse|rmse|mae|loss|correlation|"
    r"latency|speedup|throughput|runtime|performance|scores?|results?|wins?|gains?|"
    r"improv\w*|outperform\w*|reduc\w*|achiev\w*|attain\w*|yield\w*|drops?|"
    r"baseline|p[- ]?value|vs|versus)\b|\bp\s*[=<>≤≥]|准确率|精度|错误率|提升|得分|结果",
    re.I,
)
# Respect setup and document labels even when they share a sentence with an outcome.
_LABEL = re.compile(
    r"(?:\b(?:fig(?:ure)?s?|tab(?:le)?s?|eq(?:uation)?s?|sec(?:tion)?s?|appendix|"
    r"algorithm|theorem|lemma|proposition|version|step|epoch|seed|top|rank|batch(?: size)?|"
    r"dropout|learning rate|lr|weight decay|momentum|temperature|threshold|"
    r"training split|split|ratio|probability|size|n|k|d|t)|[§λαβγη])"
    r"\.?[\s:=#(\-]*(?:(?:is|of|to|at)\s+)?$|\[\s*$",
    re.I,
)
_SETUP_UNIT = re.compile(
    r"\s*(?:epochs?|runs?|seeds?|layers?|steps?|samples?|examples?|datasets?|"
    r"parameters?|trials?|classes|participants?|tasks?|images?|tokens?|GPUs?|folds?|"
    r"iterations?|heads?|models?|baselines?|dimensions?|subjects?|sentences?|batches?)\b",
    re.I,
)
_UNIT = re.compile(r"[ \t]*(?:\\?[%％]|[×xX](?!\s*\d)|pp\b|percentage points?\b|dB\b)")
_CELL = re.compile(r"[\s|&*_$()\[\]±/,:;<>≤≥†‡↑↓%=+\\−-]*")


def _is_result(text: str, match: re.Match[str]) -> bool:
    """Recognize likely measurements in prose and flattened PDF tables."""
    start, end = match.span()
    value = match.group()
    left, right = text[max(0, start - 60):start], text[end:end + 45]
    if _LABEL.search(left) or _SETUP_UNIT.match(right) or re.fullmatch(r"(?:19|20)\d{2}", value):
        return False
    if re.search(r"\d\s*[×x]\s*$", left) or re.match(r"\s*[×x]\s*\d", right):
        return False
    if _UNIT.match(right):
        # Avoid counting confidence levels, data splits and augmentation settings.
        return not (
            re.match(r"\s*%\s*(?:CI\b|bootstrap|interval|binomial|confidence|of (?:the )?(?:data|samples|training|sentences))", right, re.I)
            or (value.startswith("+") and float(value) >= 100)
        )
    if left.rstrip().endswith("±") or right.lstrip().startswith("±"):
        return True
    prefix = left.rsplit("\n", 1)[-1]
    suffix = right.split("\n", 1)[0]
    if re.fullmatch(r"\s*(?:#+\s*)?", prefix) and re.match(r"^\.?\s+[A-Z]", suffix):
        return False  # numbered section heading
    decimal = "." in value or "e" in value.lower()
    if decimal:
        if _CELL.fullmatch(prefix) and _CELL.fullmatch(suffix):
            return True  # a single numeric cell per line is common in PDF text
        if "|" in prefix + suffix or (
            not re.search(r"[=∈{}\[\]]", prefix + suffix)
            and (re.search(r"\d\.\d+\s+$", prefix) or re.match(r"\s+[-−+]?\d*\.\d+", suffix))
        ):
            return True
    elif left.endswith(("(", "[", ",")) or right.startswith((")", "]", ",000")):
        return False
    # Avoid spilling metric words across paragraphs or sentence boundaries.
    context = re.split(r"\n\s*\n|[.!?]\s+", left)[-1] + " " + re.split(r"\n\s*\n|[.!?]\s+", right)[0]
    return bool(_METRIC.search(context))


def _measurements(text: str) -> list[re.Match[str]]:
    return [m for m in _NUMBER.finditer(text) if _is_result(text, m)]


def result_coverage(text: str) -> dict[str, int | float]:
    """Estimate the fraction of result slots already pending in one blind text."""
    pending = sum(1 for _ in _PENDING.finditer(text))
    slots = pending + len(_measurements(text))
    return {"placeholders": pending, "result_slots": slots, "ratio": pending / slots if slots else 0.0}


def _mask_peer(text: str, target: float, seed: int) -> tuple[str, dict[str, Any]]:
    pending = sum(1 for _ in _PENDING.finditer(text))
    values = _measurements(text)
    slots = pending + len(values)
    want = max(1, math.floor(slots * target + 0.5)) - pending
    # Mask repeated occurrences of a score together, including in the abstract.
    # A paper's random slot, filename and other peers must not affect a resume.
    sizes = Counter(m.group() for m in values)
    order = list(sizes)
    content = re.sub(r"^# \[Paper_\d+\]\n", "", text)
    digest = hashlib.sha256(content.encode()).hexdigest()
    random.Random(f"{seed}:{digest}").shuffle(order)
    hidden: set[str] = set()
    count = 0
    for key in order:
        if count >= want:
            break
        if sizes[key] <= want - count:
            hidden.add(key)
            count += sizes[key]
    if count < want and len(hidden) < len(order):
        # Small tables or repeated results can make an exact match impossible.
        key = min((k for k in order if k not in hidden), key=sizes.get)
        if count == 0 or sizes[key] < 2 * (want - count):
            hidden.add(key)
            count += sizes[key]

    chunks = []
    last = 0
    for m in values:
        if m.group() in hidden:
            chunks.extend((text[last:m.start()], "XX"))
            last = m.end()
    chunks.append(text[last:])
    return "".join(chunks), {
        "placeholders": pending, "result_slots": slots, "masked": count,
        "ratio": (pending + count) / slots if slots else 0.0,
    }


@dataclass
class UnfinishedReview:
    """Per-evaluation configuration and private receipt for the final report."""

    seed: int
    mask_ratio: float | None = None
    audit: dict[str, Any] = field(init=False, default_factory=dict)

    def target_for(self, coverage: dict[str, int | float]) -> float:
        if self.mask_ratio is None and not coverage["placeholders"]:
            raise MaskingError(
                "No pending XX values found in the visible draft. Mark pending results with XX "
                "or specify --mask-ratio explicitly for --unfinished."
            )
        target = self.mask_ratio if self.mask_ratio is not None else float(coverage["ratio"])
        if not 0 < target <= 1:
            raise MaskingError("--mask-ratio must be in (0, 1].")
        return target

    def prepare(self, candidate: str, peers: dict[str, str]) -> dict[str, str]:
        coverage = result_coverage(candidate)
        target = self.target_for(coverage)
        masked: dict[str, str] = {}
        records = []
        warnings = []
        for pid, text in peers.items():
            masked[pid], stats = _mask_peer(text, target, self.seed)
            records.append({"paper_id": pid, **stats})
        empty = sum(not r["result_slots"] for r in records)
        if empty == len(records):
            raise MaskingError("No result values detected in peer text. Check PDF extraction and the peer pool.")
        if empty:
            warnings.append(f"No result values detected for {empty} peer(s). Their text is unchanged.")
        if any(r["result_slots"] and abs(r["ratio"] - target) > 0.05 for r in records):
            warnings.append("Some peer ratios differ from the target by over five percentage points.")
        self.audit = {
            "target_ratio": target,
            "ratio_source": "auto" if self.mask_ratio is None else "manual",
            "seed": self.seed,
            "candidate": coverage,
            "peers": records,
            "warnings": warnings,
        }
        return masked
