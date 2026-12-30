import os
import sys
import time
import pickle
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap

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


def load_tokenizer(artifact_path: str | Path) -> Tokenizer:
    with open(artifact_path, "rb") as f:
        artifact = pickle.load(f)
    return Tokenizer(
        artifact["vocab"],
        artifact["merges"],
        artifact.get("special_tokens"),
    )


def encode_dataset_to_npy(tokenizer: Tokenizer, input_path: str | Path, output_path: str | Path, batch_tokens: int = 1_000_000, copy_chunk_tokens: int = 10_000_000) -> int:
    """Stream-encode a text file to token IDs and write them as a flat uint16 .npy file."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = output_path.with_name(output_path.name + ".tmp.bin")

    print(f"=== Encoding {input_path} -> {output_path} ===")
    t0 = time.perf_counter()
    total_tokens = 0
    max_token_id = -1
    buf: list[int] = []

    with open(input_path, "r", encoding="utf-8") as src, open(tmp_bin, "wb") as dst:
        for token_id in tokenizer.encode_iterable(src):
            buf.append(token_id)
            if len(buf) >= batch_tokens:
                chunk = np.asarray(buf, dtype=np.uint16)
                chunk.tofile(dst)
                total_tokens += chunk.size
                max_token_id = max(max_token_id, int(chunk.max()))
                buf.clear()
                if total_tokens % (batch_tokens * 10) == 0:
                    elapsed = time.perf_counter() - t0
                    print(f"  {total_tokens:,} tokens written ({elapsed:.1f}s)")

        if buf:
            chunk = np.asarray(buf, dtype=np.uint16)
            chunk.tofile(dst)
            total_tokens += chunk.size
            max_token_id = max(max_token_id, int(chunk.max()))

    assert tmp_bin.stat().st_size == total_tokens * 2
    if max_token_id >= 65536:
        raise ValueError(f"Token ID {max_token_id} does not fit in uint16")

    raw = np.memmap(tmp_bin, dtype=np.uint16, mode="r")
    npy = open_memmap(output_path, mode="w+", dtype=np.uint16, shape=(len(raw),))
    for start in range(0, len(raw), copy_chunk_tokens):
        npy[start : start + copy_chunk_tokens] = raw[start : start + copy_chunk_tokens]
    npy.flush()
    del npy
    del raw
    tmp_bin.unlink()

    arr = np.load(output_path, mmap_mode="r")
    assert arr.dtype == np.uint16 and len(arr) == total_tokens
    elapsed = time.perf_counter() - t0
    print(
        f"Saved {output_path}: shape={arr.shape}, dtype={arr.dtype}, "
        f"max_token_id={max_token_id}, elapsed={elapsed:.1f}s"
    )
    del arr
    return total_tokens


def encode_tinystories():
    tokenizer = load_tokenizer("data/tinystories_vocab_merges.pkl")
    encode_dataset_to_npy(
        tokenizer,
        "data/TinyStoriesV2-GPT4-train.txt",
        "data/tinystories_train.npy",
    )
    encode_dataset_to_npy(
        tokenizer,
        "data/TinyStoriesV2-GPT4-valid.txt",
        "data/tinystories_valid.npy",
    )


def train_bpe_artifacts():
    num_procs = os.cpu_count() - 6 or 1
    specials = ["<|endoftext|>"]

    ts_pkl = "data/tinystories_vocab_merges.pkl"
    run_bpe_training(
        name="TinyStories",
        input_path="data/TinyStoriesV2-GPT4-train.txt",
        vocab_size=10_000,
        special_tokens=specials,
        output_path=ts_pkl,
        num_processes=num_procs,
    )

    owt_pkl = "data/owt_vocab_merges.pkl"
    run_bpe_training(
        name="OpenWebText",
        input_path="data/owt_train.txt",
        vocab_size=32_000,
        special_tokens=specials,
        output_path=owt_pkl,
        num_processes=num_procs,
    )


if __name__ == "__main__":
    if "--bpe" in sys.argv:
        train_bpe_artifacts()
    else:
        encode_tinystories()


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