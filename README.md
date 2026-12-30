# Language Modeling

From-scratch PyTorch implementation of a byte-level BPE tokenizer and a decoder-only Transformer language model (RoPE, causal multi-head self-attention, RMSNorm, SwiGLU, AdamW, cosine LR schedule, gradient clipping, checkpointing, data loading, and decoding).

All unit tests pass: **47 passed, 1 xfailed** (`uv run pytest`).

![Training and validation loss curves](plots/loss_curves.png)

## Results

### Tokenizer (BPE)

| Tokenizer | Vocab | Training time | Compression on its validation sample | Throughput |
|---|---:|---:|---:|---:|
| TinyStories | 10,000 | ~103 s (6 workers) | 4.10 bytes/token | ~1.52 MB/s |
| OpenWebText | 32,000 | ~20.2 min (6 workers) | 4.51 bytes/token | ~1.23 MB/s |

Tokenizing the OpenWebText sample with the TinyStories tokenizer gave 3.24 bytes/token (~39% more tokens). Token IDs were stored as `uint16` (both vocabularies are < 65,536); TinyStories tokenized splits:
- `data/tinystories_train.npy`: 541,229,347 tokens (~1.1 GB)
- `data/tinystories_valid.npy`: 5,465,883 tokens (~11 MB)

### TinyStories Transformer LM baseline

- **Architecture:** vocab 10,000, context length 256, `d_model=512`, `d_ff=1344`, 4 layers, 16 heads, RoPE theta 10,000, SwiGLU, pre-norm RMSNorm; 22,696,448 parameters.
- **Optimization:** effective batch 32 (micro-batch 32), 5,000 steps = 40,960,000 tokens (~7.6% of one epoch); AdamW (`lr` 1e-3 → 1e-4 cosine, 200 warmup steps, `betas=(0.9, 0.95)`, `eps=1e-8`, `weight_decay=0.01`), gradient clipping 1.0, seed 0.
- **Configuration/run:** `train.py` (edit config constants at the top), logging to `logs/tinystories.jsonl`; checkpoint at `checkpoints/tinystories.pt`.
- **Final metrics:** **val loss 1.6869** (perplexity **5.40**), final training loss ~1.6893, wall-clock **1,981.8 s (33.0 min)**, ~**20,680 tokens/s**, peak VRAM **4,587 MB** on an RTX 4050 Laptop (6 GB).
- Validation curve was smooth: 2.876 @ 250 → 1.945 @ 2,000 → 1.725 @ 4,000 → 1.687 @ 5,000.

Selected validation milestones:

| Step | Val loss | Perplexity | Wall-clock |
|---:|---:|---:|---:|
| 250 | 2.8763 | 17.75 | 1.7 min |
| 1,000 | 2.1758 | 8.81 | 6.6 min |
| 2,000 | 1.9447 | 6.99 | 13.2 min |
| 3,000 | 1.8107 | 6.11 | 19.8 min |
| 4,000 | 1.7249 | 5.61 | 26.4 min |
| 5,000 | 1.6869 | 5.40 | 33.0 min |

### Generated text

Prompt: `"Once upon a time"` — temperature 0.8, top-p 0.95, max 256 new tokens (`uv run python generate.py`, saved to `samples/generated.txt`):

> Once upon a time, there was a little boy named Tim. Tim loved to play with his toys and run around in the kitchen. One day, Tim found a big stove in the kitchen. He was very happy and wanted to show his mom.
> Tim ran to his mom and said, "Mom, look! I found a big stove in the kitchen!" His mom looked at the stove and said, "That is a big stove, Tim. It will be safe soon."
> But Tim did not know what an stove was. He asked his mom, "Mom, what is it?" His mom said, "It is not for cooking. It is for mom. We must wait until it is dark outside."
> Tim was sad, but he had an idea. He went to the stove and got a big spoon. He poured the big spoon into the pot. Then, he closed the stove and left the stove. Tim was happy and not anxious anymore. He knew his mom was right.


## Datasets

```bash
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz
gunzip owt_train.txt.gz
wget https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz
gunzip owt_valid.txt.gz
```
