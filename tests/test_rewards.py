from grpo_straggler_bias.rewards import (
    correctness_reward,
    extract_answer,
    extract_completion_answer,
)


def test_correct_answer():
    assert (
        correctness_reward(
            "48 + 24 = 72.\n#### 72",
            "Natalia sold 72 clips.\n#### 72",
        )
        == 1.0
    )


def test_incorrect_answer():
    assert correctness_reward("#### 24", "#### 72") == 0.0


def test_unmarked_final_answer():
    assert correctness_reward("The answer is 72.", "#### 72") == 1.0


def test_numeric_normalization():
    assert correctness_reward("#### 1,200.00", "#### 1200") == 1.0


def test_invalid_answer():
    assert extract_answer("#### unknown") is None
    assert extract_answer("#### 72 clips") is None


def test_boxed_answer():
    assert (
        correctness_reward(
            r"Therefore, the answer is \boxed{125} dollars.",
            "#### 125",
        )
        == 1.0
    )


def test_last_marked_answer_wins():
    assert (
        correctness_reward(
            "#### 5\n\nCorrection:\n#### 7",
            "#### 5",
        )
        == 0.0
    )


def test_intermediate_number_not_answer():
    assert (
        correctness_reward(
            "We calculated 125 in an intermediate step.",
            "#### 125",
        )
        == 0.0
    )


def test_reference_remains_strict():
    assert extract_answer("#### unknown") is None
    assert extract_answer("#### 72 clips") is None
    assert extract_answer("work\n#### 72") == 72


def test_explicit_unmarked_final_answer():
    assert correctness_reward("The answer is 72.", "#### 72") == 1.0

    assert (
        correctness_reward(
            "There were 16 seashells for Leigh.",
            "#### 16",
        )
        == 1.0
    )


def test_terminal_equation_with_long_clause():
    text = (
        "There are 4 remaining days in the week, "
        "so he will collect 200 / 4 = 50 tins "
        "each day for the rest of the week."
    )
    assert extract_completion_answer(text) == 50


def test_terminal_equation_with_markdown():
    text = (
        "Since the total hike was 50 kilometers, "
        "he has 50 - 35 = **15** kilometers "
        "left to hike on the third day."
    )
    assert extract_completion_answer(text) == 15


def test_markdown_heading_number():
    assert extract_completion_answer("# 18") == 18
    assert correctness_reward("# 18", "#### 19") == 0.0


def test_latex_terminal_equation():
    text = r"\[100 \div 4 = 25 \] tins per day."

    assert extract_completion_answer(text) == 25
    assert correctness_reward(text, "#### 50") == 0.0


def test_ambiguous_final_line_abstains():
    assert extract_completion_answer("He had 3 cats and 2 dogs.") is None

    assert (
        extract_completion_answer(
            "Without additional information it is impossible "
            "to give an exact numerical answer."
        )
        is None
    )


def test_last_explicit_marked_answer_wins():
    assert extract_completion_answer("#### 10\nLater corrected:\n#### 16") == 16


def test_wrong_answer_not_credited():
    assert (
        correctness_reward(
            "Therefore, 4 remains in the bank.",
            "#### 5",
        )
        == 0.0
    )
