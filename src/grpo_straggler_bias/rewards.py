"""Deterministic GSM8K answer extraction and binary correctness reward.

The extractor identifies the model's *final intended numerical answer*, not the
quality of its reasoning. It never uses the reference answer during extraction.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

# Signed integers/decimals, optionally with thousands separators.
NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"

_HASH_ANSWER = re.compile(rf"(?<!#)####(?!#)\s*\$?\s*(?P<num>{NUMBER})(?![\d,])")

# GSM8K reference answers must have a standalone final marker.
_REFERENCE_LINE = re.compile(rf"\s*####\s*(?P<num>{NUMBER})\s*")

_BOXED_ANSWER = re.compile(rf"\\boxed\{{\s*\$?\s*(?P<num>{NUMBER})\s*\}}")

_BARE_NUMBER = re.compile(
    rf"^\s*(?:\#{{1,6}}\s*)?\$?\s*(?P<num>{NUMBER})"
    r"(?:\s+[A-Za-z]+){0,4}[.!]?\s*$"
)

_NUMBER_IN_TEXT = re.compile(rf"(?<![\w.])\$?\s*(?P<num>{NUMBER})(?!\w)")

# Final equation, including optional Markdown/LaTeX formatting.
_TERMINAL_EQUATION = re.compile(
    rf"=\s*(?:\\\(\s*)?(?:\*\*)?\$?\s*(?P<num>{NUMBER})(?![\d,])"
    r"(?:\*\*)?(?:\\\))?(?:\s+\\\])?"
    r"(?:\s+[A-Za-z]+(?:[-'][A-Za-z]+)?){0,24}\s*[.!]?\s*$"
)

_FINAL_CUE = re.compile(
    r"\b(?:therefore|thus|hence|finally|conclusion|"
    r"answer|result|total|altogether|remaining|left|"
    r"there\s+(?:is|are|were)|has|have|had|gets|got|"
    r"keeps|received|receives|needed|needs|would|"
    r"will|equals|so)\b",
    flags=re.IGNORECASE,
)


def _as_decimal(raw: str) -> Decimal | None:
    try:
        value = Decimal(raw.replace(",", ""))
    except (InvalidOperation, ValueError):
        return None
    return value if value.is_finite() else None


def extract_answer(text: str) -> Decimal | None:
    """Strict GSM8K reference-answer extraction.

    Accept only a standalone '#### <number>' line.
    Reject units, trailing text, and partial numeric prefixes.
    """
    markers = [line for line in text.splitlines() if "####" in line]

    if not markers:
        return None

    match = _REFERENCE_LINE.fullmatch(markers[-1])

    return _as_decimal(match.group("num")) if match else None


def _unmarked_final_answer(text: str) -> Decimal | None:
    """Conservative fallback for natural-language final answers."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    if not lines:
        return None

    # Inspect only the final nonempty line.
    last = lines[-1]

    # Normalize light Markdown and LaTeX formatting.
    last = (
        last.replace("**", "").replace(r"\(", "").replace(r"\)", "").strip().strip("`")
    )

    # 1. Terminal computation:
    # "48 / 3 = 16 seashells."
    # "He will collect 200 / 4 = 50 tins each day."
    equation = _TERMINAL_EQUATION.search(last)

    if equation:
        return _as_decimal(equation.group("num"))

    # 2. Standalone answer:
    # "16", "$4", "55 blocks.", "# 18"
    bare = _BARE_NUMBER.fullmatch(last)

    if bare:
        return _as_decimal(bare.group("num"))

    # 3. Unambiguous concluding statement:
    # "There were 16 seashells for Leigh."
    # "Therefore, the answer is 16."
    numbers = list(_NUMBER_IN_TEXT.finditer(last))

    if len(numbers) == 1 and _FINAL_CUE.search(last):
        return _as_decimal(numbers[0].group("num"))

    # Ambiguous: abstain rather than guess.
    return None


def extract_completion_answer(text: str) -> Decimal | None:
    """Extract the model's intended final numerical answer.

    Priority:
    1. Last explicit #### or boxed answer near the end
    2. Terminal equation
    3. Standalone answer
    4. Unambiguous concluding statement
    """
    marked = list(_HASH_ANSWER.finditer(text)) + list(_BOXED_ANSWER.finditer(text))

    if marked:
        final_mark = max(
            marked,
            key=lambda m: m.start(),
        )

        # Reject early markers followed by substantial text.
        if len(text[final_mark.end() :].strip()) <= 120:
            return _as_decimal(final_mark.group("num"))

    return _unmarked_final_answer(text)


def correctness_reward(
    completion: str,
    reference: str,
) -> float:
    """Binary reward based only on final-answer correctness."""
    prediction = extract_completion_answer(completion)
    target = extract_answer(reference)

    return float(prediction is not None and target is not None and prediction == target)
