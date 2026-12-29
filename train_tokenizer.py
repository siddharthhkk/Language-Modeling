import os
import time
import pickle
from pathlib import Path

# Adjust the import path to match where your train_bpe and Tokenizer live
from tokenizer import train_bpe, Tokenizer


def run_bpe_training(name: str, input_path: str | Path, vocab_size: int, special_tokens: list[str], output_path: str | Path, num_processes: int):
    """Runs BPE training, logs wall-clock time & sizes, and saves artifacts to pickle."""
    print(f"=== Starting BPE Training: {name} ===")
    print(f"Input: {input_path} | Target Vocab: {vocab_size} | Processes: {num_processes}")

    start_time = time.perf_counter()
    vocab, merges = train_bpe(
        input_path=input_path,
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        num_processes=num_processes,
    )
    elapsed = time.perf_counter() - start_time

    print(f"[{name}] Wall-clock time: {elapsed:.2f}s ({elapsed / 60:.2f} min)")
    print(f"[{name}] Sizes: (len(vocab)={len(vocab)}, len(merges)={len(merges)})")

    # Ensure output directory exists and dump dictionary
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    
    artifact = {
        "vocab": vocab,
        "merges": merges,
        "special_tokens": special_tokens,
    }
    with open(out_file, "wb") as f:
        pickle.dump(artifact, f)
    print(f"[{name}] Saved tokenizer artifacts to {out_file}\n")

    return vocab, merges


if __name__ == "__main__":
    # Reserve 1-2 cores if you want the OS to stay responsive, or use all available cores
    num_procs = os.cpu_count()-6 or 1
    specials = ["<|endoftext|>"]

    # 1. TinyStories Run (10k vocab)
    ts_pkl = "data/tinystories_vocab_merges.pkl"
    run_bpe_training(
        name="TinyStories",
        input_path="data/TinyStoriesV2-GPT4-train.txt",
        vocab_size=10_000,
        special_tokens=specials,
        output_path=ts_pkl,
        num_processes=num_procs,
    )

    # 2. OpenWebText (OWT) Run (32k vocab)
    owt_pkl = "data/owt_vocab_merges.pkl"
    run_bpe_training(
        name="OpenWebText",
        input_path="data/owt_train.txt",
        vocab_size=32_000,
        special_tokens=specials,
        output_path=owt_pkl,
        num_processes=num_procs,
    )


# === Starting BPE Training: TinyStories ===
# Input: cs336_basics/data/TinyStoriesV2-GPT4-train.txt | Target Vocab: 10000 | Processes: 6
# unique chunks: 59933
# [TinyStories] Wall-clock time: 103.53s (1.73 min)
# [TinyStories] Sizes: (len(vocab)=10000, len(merges)=9743)
# [TinyStories] Saved tokenizer artifacts to cs336_basics/data/tinystories_vocab_merges.pkl

# === Starting BPE Training: OpenWebText ===
# Input: cs336_basics/data/owt_train.txt | Target Vocab: 32000 | Processes: 6
# unique chunks: 6601890
# [OpenWebText] Wall-clock time: 1213.77s (20.23 min)
# [OpenWebText] Sizes: (len(vocab)=32000, len(merges)=31743)
# [OpenWebText] Saved tokenizer artifacts to cs336_basics/data/owt_vocab_merges.pkl