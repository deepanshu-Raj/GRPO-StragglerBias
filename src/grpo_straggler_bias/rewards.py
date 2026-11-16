import re
from decimal import Decimal

ANSWER_PATTERN = re.compile(
    r"####\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d+)?)\s*[.!]?\s*$"
)

NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"

MARKED_ANSWER_PATTERN = re.compile(
    rf"(?<!#)####(?!#)\s*({NUMBER})"
    rf"|\\boxed\s*\{{\s*({NUMBER})\s*\}}"
)


def extract_completion_answer(text: str) -> Decimal | None:
    matches = list(MARKED_ANSWER_PATTERN.finditer(text))

    if not matches:
        return None

    last = matches[-1]

    # Exclude intermediate calculations and early markers.
    if len(text[last.end() :].strip()) > 120:
        return None

    value = last.group(1) or last.group(2)
    return Decimal(value.replace(",", ""))


def extract_answer(text: str) -> Decimal | None:
    """Extract the final GSM8K numerical answer."""
    match = ANSWER_PATTERN.search(text)

    if match is None:
        return None

    return Decimal(match.group(1).replace(",", ""))


def correctness_reward(
    completion: str,
    reference: str,
) -> float:
    """Binary reward for exact numerical correctness."""
    prediction = extract_completion_answer(completion)
    target = extract_answer(reference)

    if target is None:
        raise ValueError("Invalid GSM8K reference answer")

    return float(prediction is not None and prediction == target)
