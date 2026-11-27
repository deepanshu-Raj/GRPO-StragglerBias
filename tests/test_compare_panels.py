"""analysis/panel/compare_panels.py on SYNTHETIC panels with known differences."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "panel"))
from compare_panels import compare  # noqa: E402


def write_panel(d: Path, rp: float, long_wrong: bool, seed: int) -> Path:
    rng = np.random.default_rng(seed)
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"repetition_penalty": rp}))
    for i in range(12):
        L = rng.integers(50, 400, size=32)
        p = np.where(L > np.quantile(L, 0.75), 0.1, 0.7) if long_wrong else np.full(32, 0.6)
        r = (rng.random(32) < p).astype(float)
        rows = [
            {"dataset_idx": 100 + i, "length": int(L[j]), "reward": r[j], "finished_eos": True}
            for j in range(32)
        ]
        (d / f"responses_{i}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    return d


def test_identical_panels_have_zero_paired_difference(tmp_path):
    a = write_panel(tmp_path / "a", 1.1, True, 0)
    res = compare(a, a)
    assert res["prompts_in_common"] == 12
    for k in ("mean_length", "reward", "quarter_gap", "truncated"):
        assert res["stats"][k]["b_minus_a"] == [0.0, 0.0, 0.0]


def test_length_reward_gap_detected(tmp_path):
    a = write_panel(tmp_path / "a", 1.1, True, 0)
    b = write_panel(tmp_path / "b", 1.0, False, 1)
    res = compare(a, b)
    assert (res["a"]["repetition_penalty"], res["b"]["repetition_penalty"]) == (1.1, 1.0)
    gap = res["stats"]["long2_short6"]
    assert gap["a"][2] < 0  # long responses wrong in A: CI below 0
    assert gap["b_minus_a"][1] > 0  # the gap closes in B
