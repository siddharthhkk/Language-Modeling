import json
from pathlib import Path

import torch

from model import TransformerLM
from train_tokenizer import load_tokenizer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TOKENIZER_PATH = "data/tinystories_vocab_merges.pkl"
CHECKPOINT_PATH = "checkpoints/tinystories.pt"
LOG_PATH = "logs/tinystories.jsonl"

PROMPT = "Once upon a time"
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.8
TOP_P = 0.95
OUTPUT_PATH = "samples/generated.txt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DEFAULT_MODEL_CONFIG = {
    "vocab_size": 10000,
    "context_length": 256,
    "d_model": 512,
    "num_layers": 4,
    "num_heads": 16,
    "d_ff": 1344,
    "rope_theta": 10000.0,
}


def load_model_config(log_path=LOG_PATH):
    config = dict(DEFAULT_MODEL_CONFIG)
    log_path = Path(log_path)
    if log_path.exists():
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                if record.get("type") == "config":
                    for key in config:
                        if key in record:
                            config[key] = record[key]
                    break
    return config


def load_trained_model(checkpoint_path=CHECKPOINT_PATH, config=None):
    if config is None:
        config = load_model_config()
    model = TransformerLM(
        vocab_size=config["vocab_size"],
        context_length=config["context_length"],
        d_model=config["d_model"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"],
        d_ff=config["d_ff"],
        rope_theta=config["rope_theta"],
        device=DEVICE,
        dtype=torch.float32,
    )
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, config


@torch.no_grad()
def generate_ids(
    model,
    tokenizer,
    prompt,
    max_new_tokens=MAX_NEW_TOKENS,
    temperature=TEMPERATURE,
    top_p=TOP_P,
    context_length=None,
    device=DEVICE,
):
    if context_length is None:
        context_length = model.layers[0].attn.rope.cos.shape[0]
    eot_id = tokenizer.special_tokens_to_ids.get("<|endoftext|>")

    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [eot_id if eot_id is not None else 0]
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    generated = []
    for _ in range(max_new_tokens):
        window = input_ids[:, -context_length:]
        logits = model(window)[0, -1, :]

        if temperature <= 0:
            next_token = torch.argmax(logits)
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            if top_p < 1.0:
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                keep = cumulative_probs <= top_p
                keep[0] = True
                filtered_probs = torch.zeros_like(probs)
                filtered_probs[sorted_indices[keep]] = sorted_probs[keep]
                probs = filtered_probs / filtered_probs.sum()
            next_token = torch.multinomial(probs, num_samples=1).squeeze(0)

        next_id = int(next_token.item())
        if eot_id is not None and next_id == eot_id:
            break
        generated.append(next_id)
        input_ids = torch.cat(
            [input_ids, next_token.view(1, 1).to(input_ids.dtype)],
            dim=1,
        )

    return ids + generated


def generate_text(
    model,
    tokenizer,
    prompt=PROMPT,
    max_new_tokens=MAX_NEW_TOKENS,
    temperature=TEMPERATURE,
    top_p=TOP_P,
    context_length=None,
    device=DEVICE,
):
    ids = generate_ids(
        model,
        tokenizer,
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        context_length=context_length,
        device=device,
    )
    return tokenizer.decode(ids)


def main():
    tokenizer = load_tokenizer(TOKENIZER_PATH)
    model, config = load_trained_model()
    print(f"Loaded model config: {config}")
    print(
        f"Generating from prompt: {PROMPT!r} "
        f"(max_new_tokens={MAX_NEW_TOKENS}, temperature={TEMPERATURE}, top_p={TOP_P})"
    )
    text = generate_text(
        model,
        tokenizer,
        prompt=PROMPT,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        context_length=config["context_length"],
        device=DEVICE,
    )
    print("\n" + text)
    output_path = Path(OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
    print(f"\nSaved generated text to {output_path}")


if __name__ == "__main__":
    main()
