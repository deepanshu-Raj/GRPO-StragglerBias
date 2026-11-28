"""The gradient panel must sample like training (TRL GRPOTrainer), not like the checkpoint's
generation_config.json defaults (Qwen2.5-Instruct ships repetition_penalty=1.1)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "panel"))
from generate_panel import REVISIONS, sampling_kwargs  # noqa: E402
from generate_panel import parse_args as panel_args  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def test_defaults_match_grpo_config():
    trl = pytest.importorskip("trl")
    fields = trl.GRPOConfig.__dataclass_fields__
    kw = sampling_kwargs(panel_args(["--out", "unused"]))
    assert kw["repetition_penalty"] == fields["repetition_penalty"].default == 1.0
    assert kw["min_p"] is fields["min_p"].default is None
    # scripts/train_grpo_full_finetune.py sets these explicitly
    assert (kw["temperature"], kw["top_p"], kw["top_k"]) == (1.0, 0.95, 0)


def test_effective_generation_config_has_no_checkpoint_penalty():
    """Build generate()'s effective config on a weightless (meta) model from the cached config."""
    torch = pytest.importorskip("torch")
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig

    try:
        path = snapshot_download(MODEL, revision=REVISIONS[MODEL], local_files_only=True)
    except Exception:  # noqa: BLE001  (no local HF cache: nothing to check against)
        pytest.skip("model config not cached locally")
    shipped = GenerationConfig.from_pretrained(path)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(path))
    model.generation_config = shipped
    kw = sampling_kwargs(panel_args(["--out", "unused"]))
    without = {k: v for k, v in kw.items() if k != "repetition_penalty"}
    eff_without, _ = model._prepare_generation_config(None, **without)
    eff, _ = model._prepare_generation_config(None, **kw)
    assert eff_without.repetition_penalty == shipped.repetition_penalty == 1.1  # the old bug
    assert eff.repetition_penalty == 1.0
    assert (eff.temperature, eff.top_p, eff.top_k) == (1.0, 0.95, 0)


def test_finetuned_checkpoint_and_greedy_eval_inherit_penalty(tmp_path):
    """A GRPO-trained checkpoint keeps the base generation_config (TRL only sets pad_token_id,
    grpo_trainer.py:409), and scripts/evaluate_gsm8k.py's greedy generate() call does not set
    repetition_penalty, so pretrained and fine-tuned evaluations both decode with 1.1."""
    torch = pytest.importorskip("torch")
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, GenerationConfig, Qwen2Config

    try:
        path = snapshot_download(MODEL, revision=REVISIONS[MODEL], local_files_only=True)
    except Exception:  # noqa: BLE001
        pytest.skip("model config not cached locally")
    cfg = Qwen2Config(  # tiny stand-in; only the generation config matters here
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=64,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg)
    model.generation_config = GenerationConfig.from_pretrained(path)
    model.generation_config.pad_token_id = 0  # the only change GRPOTrainer makes
    model.save_pretrained(tmp_path)  # what Trainer checkpoints do
    reloaded = AutoModelForCausalLM.from_pretrained(tmp_path)
    eval_kwargs = dict(do_sample=False, max_new_tokens=4, pad_token_id=0)  # evaluate_gsm8k.py
    eff, _ = reloaded._prepare_generation_config(None, **eval_kwargs)
    assert reloaded.generation_config.repetition_penalty == 1.1
    assert eff.repetition_penalty == 1.1 and eff.do_sample is False
