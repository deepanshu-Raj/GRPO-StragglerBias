#!/usr/bin/env python3
"""C0: full-group GRPO training smoke test on GSM8K."""

import argparse

import torch
from datasets import load_from_disk
from huggingface_hub import snapshot_download
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from grpo_straggler_bias.rewards import correctness_reward

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

# Keep this P2 prompt identical to scripts/pilot_generation.py.
SYSTEM_PROMPT = (
    "You are a mathematics tutor solving grade-school word problems. "
    "First, show the arithmetic calculations needed to solve the problem. "
    "Explain each calculation in a short sentence. "
    "Do not skip directly to the final answer. "
    "After completing the calculations, end with a final line "
    "formatted exactly as: #### <number>. "
    "Do not write anything after that line."
)

EXAMPLE_QUESTION = (
    "Mia buys 3 packets of stickers. Each packet contains "
    "6 stickers. She gives away 4 stickers. "
    "How many stickers does Mia have left?"
)

EXAMPLE_SOLUTION = (
    "Mia buys 3 packets with 6 stickers each.\n"
    "The total is 3 * 6 = 18 stickers.\n"
    "She gives away 4, leaving 18 - 4 = 14 stickers.\n"
    "#### 14"
)


def make_prompt(question):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": EXAMPLE_QUESTION},
        {"role": "assistant", "content": EXAMPLE_SOLUTION},
        {"role": "user", "content": question},
    ]


def reward_fn(completions, answer, **kwargs):
    """TRL calls this once per generation batch; `answer` is from GSM8K."""
    texts = [
        completion[0]["content"] if isinstance(completion, list) else completion
        for completion in completions
    ]
    return [
        correctness_reward(text, reference)
        for text, reference in zip(texts, answer, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA GPU is required")

    model_path = snapshot_download(
        repo_id=MODEL, revision=REVISION, local_files_only=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, local_files_only=True
    )

    dataset = load_from_disk("data/gsm8k_main")["train"]
    dataset = dataset.map(
        lambda ex: {"prompt": make_prompt(ex["question"])},
        remove_columns=["question"],
    )

    config = GRPOConfig(
        output_dir="checkpoints/c0_qwen2.5-1.5b_t1.0",
        seed=42,
        data_seed=42,
        max_steps=args.steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-5,
        lr_scheduler_type="constant",
        bf16=True,
        gradient_checkpointing=True,
        num_generations=8,
        num_iterations=1,
        max_completion_length=2048,
        temperature=1.0,
        top_p=0.95,
        top_k=0,
        loss_type="dr_grpo",
        scale_rewards="none",
        beta=0.0,
        mask_truncated_completions=False,
        use_vllm=False,
        remove_unused_columns=False,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
    )

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    trainer = GRPOTrainer(
        model=model,
        args=config,
        reward_funcs=reward_fn,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    total = sum(p.numel() for p in trainer.model.parameters())
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)

    print(f"Total parameters: {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print(f"Trainable percentage: {100 * trainable / total:.3f}%")

    trainer.train()
    print("C0 training smoke test completed")


if __name__ == "__main__":
    main()
