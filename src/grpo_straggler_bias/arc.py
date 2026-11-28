import re
import string

SYSTEM_PROMPT = (
    "You are a science tutor answering multiple-choice questions. "
    "Explain your reasoning before selecting the correct option. "
    "End your response with #### followed by only the option letter. "
    "Do not include the option text after the letter. "
    "Do not write anything after the final answer."
)

DEMO_QUESTION = (
    "Which material is the best conductor of electricity?\n\n"
    "A. Rubber\n"
    "B. Glass\n"
    "C. Copper\n"
    "D. Plastic"
)

DEMO_ANSWER = (
    "Metals conduct electricity because they contain mobile electrons.\n"
    "Rubber, glass, and plastic are electrical insulators.\n"
    "Copper is a metal and a good electrical conductor.\n"
    "#### C"
)


MARKER_PATTERN = re.compile(
    r"(?<!#)####(?!#)[ \t]*"
    r"(?:\*{1,2})?"
    r"(?:(?:final\s+answer|(?:correct\s+)?answer)\s*[:：]\s*)?"
    r"(?:\*{1,2})?"
    r"(?:option\s+|choice\s+)?"
    r"\(?([A-Z])\)?"
    r"(?=[ \t]*(?:[.):*\-]|\n|\Z))",
    re.IGNORECASE,
)

FALLBACK_PATTERN = re.compile(
    r"\b(?:final answer|correct answer|most accurate answer"
    r"|best answer(?: to this question)?|the answer)"
    r"(?:\s+is\b\s*[:：]?\s*|[ \t]*[:：]\s*)"
    r"(?:\*{1,2})?"
    r"(?:(?:option|choice)\s+)?"
    r"\(?([A-Z])\)?"
    r"(?=[ \t]*(?:[.):*\-]|\n|\Z))",
    re.IGNORECASE,
)

OPTION_LINE_PATTERN = re.compile(
    r"^\s*(?:#{1,3}[ \t]+)?"
    r"(?:\*{1,2})?"
    r"(?:(?:[Oo]ption|[Cc]hoice)\s+)?"
    r"([A-Z])"
    r"(?:[.):](?:\s|$)|\s*$)"
)


def prepare_arc_example(example):
    labels = example["choices"]["label"]
    texts = example["choices"]["text"]

    options = list(string.ascii_uppercase[: len(labels)])
    mapping = dict(zip(labels, options))

    question = example["question"] + "\n\n"
    question += "\n".join(f"{option}. {text}" for option, text in zip(options, texts))

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": DEMO_QUESTION},
        {"role": "assistant", "content": DEMO_ANSWER},
        {"role": "user", "content": question},
    ]

    return {
        "prompt": messages,
        "answer": mapping[example["answerKey"]],
        "options": options,
    }


def extract_arc_answer(completion, options):
    # Priority 1: explicit #### marker.
    matches = MARKER_PATTERN.findall(completion)

    if matches:
        answer = matches[-1].upper()
        return answer if answer in options else None

    # Priority 2: explicit answer declaration.
    matches = FALLBACK_PATTERN.findall(completion)

    if matches:
        answer = matches[-1].upper()
        return answer if answer in options else None

    # Priority 3: unambiguous standalone option.
    lines = [line.strip() for line in completion.splitlines() if line.strip()]

    hits = []

    for i, line in enumerate(lines):
        match = OPTION_LINE_PATTERN.match(line)

        if match:
            hits.append((i, match.group(1)))

    unique_answers = {answer for _, answer in hits}

    # Reject enumerations containing multiple options.
    if len(unique_answers) != 1:
        return None

    # Require the option at the beginning or end.
    if not any(i in (0, len(lines) - 1) for i, _ in hits):
        return None

    answer = hits[0][1]

    return answer if answer in options else None


def arc_reward(completion, answer, options):
    return float(extract_arc_answer(completion, options) == answer)
