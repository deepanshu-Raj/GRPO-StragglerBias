import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def main():
    # Load one GSM8K training example.
    dataset = load_dataset("openai/gsm8k", "main", split="train[:1]")
    example = dataset[0]

    print("Question:", example["question"])
    print("Ground truth:", example["answer"].split("####")[-1].strip())

    # Initialize the policy model.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
        )
        .to("cuda")
        .eval()
    )

    print("Model:", MODEL_ID)
    print("Parameters:", sum(p.numel() for p in model.parameters()))

    # Format the question using Qwen's chat template.
    messages = [
        {
            "role": "user",
            "content": (example["question"] + "\nEnd your answer with: #### <number>"),
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda")

    # Generate one response, without parameter updates.
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    completion_tokens = outputs[0, inputs["input_ids"].shape[1] :]
    completion = tokenizer.decode(completion_tokens, skip_special_tokens=True)

    print("\nGenerated response:\n", completion)
    print("Completion tokens:", len(completion_tokens))
    print(
        "Peak GPU allocated (GB):",
        round(torch.cuda.max_memory_allocated() / 1e9, 2),
    )
    print("\nS2.1: PASS")


if __name__ == "__main__":
    main()
