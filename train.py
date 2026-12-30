import json
import time
from pathlib import Path

import numpy as np
import torch

from model import (
    TransformerLM,
    cross_entropy,
    gradient_clipping,
    load_checkpoint,
    save_checkpoint,
)
from optimizer import AdamW, lr_cosine_schedule

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TRAIN_DATA = "data/tinystories_train.npy"
VALID_DATA = "data/tinystories_valid.npy"

VOCAB_SIZE = 10000
CONTEXT_LENGTH = 256
D_MODEL = 512
NUM_LAYERS = 4
NUM_HEADS = 16
D_FF = 1344
ROPE_THETA = 10000.0

# Effective batch size per optimizer step: BATCH_SIZE = MICRO_BATCH_SIZE * accum.
BATCH_SIZE = 32
MICRO_BATCH_SIZE = 32
STEPS = 5000

LEARNING_RATE = 1e-3
MIN_LR = 1e-4
WARMUP_STEPS = 200
BETAS = (0.9, 0.95)
EPS = 1e-8
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0

LOG_EVERY = 10
EVAL_EVERY = 250
EVAL_BATCHES = 20
EVAL_BATCH_SIZE = 16
SAVE_EVERY = 500

CHECKPOINT_PATH = "checkpoints/tinystories.pt"
RESUME = False
LOG_PATH = "logs/tinystories.jsonl"
SEED = 0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def get_batch(dataset, batch_size, context_length, device):
    num_starting_indices = len(dataset) - context_length
    starts = np.random.randint(0, num_starting_indices, size=batch_size)
    offsets = np.arange(context_length + 1)
    sequences = dataset[starts[:, None] + offsets[None, :]]
    x = torch.tensor(sequences[:, :-1], dtype=torch.long, device=device)
    y = torch.tensor(sequences[:, 1:], dtype=torch.long, device=device)
    return x, y


def make_eval_starts(dataset_length, context_length, eval_batches, eval_batch_size, seed):
    num_starting_indices = dataset_length - context_length
    rng = np.random.default_rng(seed + 1)
    return rng.integers(
        0,
        num_starting_indices,
        size=(eval_batches, eval_batch_size),
    )


def evaluate(model, valid_data, val_starts):
    model.eval()
    offsets = np.arange(CONTEXT_LENGTH + 1)
    total_loss = 0.0
    with torch.no_grad():
        for starts in val_starts:
            sequences = valid_data[starts[:, None] + offsets[None, :]]
            x = torch.tensor(sequences[:, :-1], dtype=torch.long, device=DEVICE)
            y = torch.tensor(sequences[:, 1:], dtype=torch.long, device=DEVICE)
            logits = model(x)
            loss = cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))
            total_loss += loss.item()
    model.train()
    return total_loss / len(val_starts)


def log_record(log_path, record):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def peak_vram_mb():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return 0.0


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.set_float32_matmul_precision("high")

    assert BATCH_SIZE % MICRO_BATCH_SIZE == 0
    grad_accum_steps = BATCH_SIZE // MICRO_BATCH_SIZE
    tokens_per_step = BATCH_SIZE * CONTEXT_LENGTH
    total_tokens = STEPS * tokens_per_step

    print(f"Device: {DEVICE}")
    print(
        f"Config: vocab={VOCAB_SIZE}, context={CONTEXT_LENGTH}, d_model={D_MODEL}, "
        f"layers={NUM_LAYERS}, heads={NUM_HEADS}, d_ff={D_FF}"
    )
    print(
        f"Batch: effective={BATCH_SIZE}, micro={MICRO_BATCH_SIZE}, accum={grad_accum_steps}, "
        f"steps={STEPS}, total_tokens={total_tokens:,}"
    )

    train_data = np.load(TRAIN_DATA, mmap_mode="r")
    valid_data = np.load(VALID_DATA, mmap_mode="r")
    print(
        f"Data: train={len(train_data):,} tokens ({train_data.dtype}), "
        f"valid={len(valid_data):,} tokens ({valid_data.dtype})"
    )

    model = TransformerLM(
        vocab_size=VOCAB_SIZE,
        context_length=CONTEXT_LENGTH,
        d_model=D_MODEL,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        d_ff=D_FF,
        rope_theta=ROPE_THETA,
        device=DEVICE,
        dtype=torch.float32,
    )
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=BETAS,
        eps=EPS,
        weight_decay=WEIGHT_DECAY,
    )

    checkpoint_path = Path(CHECKPOINT_PATH)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    start_step = 0
    if RESUME and checkpoint_path.exists():
        start_step = load_checkpoint(checkpoint_path, model, optimizer)
        print(f"Resumed from {checkpoint_path} at step {start_step}")

    Path(LOG_PATH).parent.mkdir(parents=True, exist_ok=True)
    if not RESUME and Path(LOG_PATH).exists():
        Path(LOG_PATH).unlink()

    log_record(
        LOG_PATH,
        {
            "type": "config",
            "vocab_size": VOCAB_SIZE,
            "context_length": CONTEXT_LENGTH,
            "d_model": D_MODEL,
            "num_layers": NUM_LAYERS,
            "num_heads": NUM_HEADS,
            "d_ff": D_FF,
            "rope_theta": ROPE_THETA,
            "batch_size": BATCH_SIZE,
            "micro_batch_size": MICRO_BATCH_SIZE,
            "steps": STEPS,
            "learning_rate": LEARNING_RATE,
            "min_lr": MIN_LR,
            "warmup_steps": WARMUP_STEPS,
            "betas": list(BETAS),
            "eps": EPS,
            "weight_decay": WEIGHT_DECAY,
            "grad_clip": GRAD_CLIP,
            "seed": SEED,
        },
    )

    val_starts = make_eval_starts(
        len(valid_data),
        CONTEXT_LENGTH,
        EVAL_BATCHES,
        EVAL_BATCH_SIZE,
        SEED,
    )

    model.train()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    train_start = time.perf_counter()
    interval_loss = 0.0
    interval_steps = 0
    last_eval_loss = None

    for step in range(start_step, STEPS):
        lr = lr_cosine_schedule(
            step,
            LEARNING_RATE,
            MIN_LR,
            WARMUP_STEPS,
            STEPS,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum_steps):
            x, y = get_batch(train_data, MICRO_BATCH_SIZE, CONTEXT_LENGTH, DEVICE)
            logits = model(x)
            loss = cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))
            (loss / grad_accum_steps).backward()
            step_loss += loss.item() / grad_accum_steps

        gradient_clipping(model.parameters(), GRAD_CLIP)
        optimizer.step()

        interval_loss += step_loss
        interval_steps += 1

        completed_steps = step + 1
        if completed_steps % LOG_EVERY == 0:
            elapsed = time.perf_counter() - train_start
            tokens_processed = (completed_steps - start_step) * tokens_per_step
            tokens_per_sec = tokens_processed / elapsed if elapsed > 0 else 0.0
            avg_loss = interval_loss / interval_steps
            record = {
                "type": "train",
                "step": completed_steps,
                "wall_time": elapsed,
                "lr": lr,
                "train_loss": avg_loss,
                "tokens": completed_steps * tokens_per_step,
                "tokens_per_sec": tokens_per_sec,
                "peak_vram_mb": peak_vram_mb(),
            }
            log_record(LOG_PATH, record)
            print(
                f"step {completed_steps}/{STEPS} | loss {avg_loss:.4f} | lr {lr:.3e} | "
                f"tokens/s {tokens_per_sec:.0f} | VRAM {record['peak_vram_mb']:.0f} MB"
            )
            interval_loss = 0.0
            interval_steps = 0

        if completed_steps % EVAL_EVERY == 0 or completed_steps == STEPS:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            val_loss = evaluate(model, valid_data, val_starts)
            last_eval_loss = val_loss
            elapsed = time.perf_counter() - train_start
            record = {
                "type": "eval",
                "step": completed_steps,
                "wall_time": elapsed,
                "val_loss": val_loss,
                "perplexity": float(np.exp(val_loss)),
                "peak_vram_mb": peak_vram_mb(),
            }
            log_record(LOG_PATH, record)
            print(
                f"  eval step {completed_steps}: val_loss {val_loss:.4f} | "
                f"ppl {np.exp(val_loss):.2f}"
            )

        if completed_steps % SAVE_EVERY == 0 or completed_steps == STEPS:
            save_checkpoint(model, optimizer, completed_steps, checkpoint_path)
            print(f"  saved checkpoint to {checkpoint_path} at step {completed_steps}")

    total_elapsed = time.perf_counter() - train_start
    print(
        f"Done: {STEPS - start_step} steps in {total_elapsed:.1f}s, "
        f"{(STEPS - start_step) * tokens_per_step / total_elapsed:.0f} tok/s"
    )
    if last_eval_loss is not None:
        print(f"Final val_loss: {last_eval_loss:.4f}")


if __name__ == "__main__":
    main()
