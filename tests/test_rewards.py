from grpo_straggler_bias.rewards import (
    correctness_reward,
    extract_answer,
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


def test_missing_final_marker():
    assert correctness_reward("The answer is 72.", "#### 72") == 0.0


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
