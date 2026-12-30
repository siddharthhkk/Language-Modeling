# CS336 Assignment 1 — Writeup

## 2. Byte-Pair Encoding Tokenizer

### (unicode1) Understanding Unicode

**(a)** `chr(0)` returns the null character U+0000 (written `'\x00'` in Python), the Unicode NUL code point.

**(b)** `repr(chr(0))` displays the escaped representation `'\x00'`, whereas `print(chr(0))` emits the actual NUL character, which has no visible glyph and therefore prints as nothing (followed by `print`'s newline).

**(c)** Python stores an embedded NUL as an ordinary one-character string and `print` hides it, but many C-based APIs, terminals, and text tools treat U+0000 as a string terminator or drop/mishandle it, so embedded NULs can truncate or corrupt text when passed outside Python.

### (unicode2) Unicode Encodings

**(a)** UTF-8 is ASCII-compatible and uses one byte per ASCII character (versus two bytes per UTF-16 code unit and four per UTF-32 code point), uses a compact variable-length 1–4 byte encoding for all Unicode, has no endianness/BOM ambiguity, and is the dominant encoding on the web; for example, `"hello"` is 5 bytes in UTF-8, 10 in UTF-16, and 20 in UTF-32. Training byte-level BPE on UTF-8 therefore avoids the bloat and many zero bytes of UTF-16/UTF-32 while still supporting all of Unicode without out-of-vocabulary tokens.

**(b)** For example, the input byte string `b'\xc3\xa9'` is the UTF-8 encoding of `"é"` and should decode to `"é"`. The function is wrong because it decodes each byte separately: `b'\xc3'` is a two-byte lead byte that must be decoded together with the continuation byte `b'\xa9'`, so `bytes([0xc3]).decode("utf-8")` raises `UnicodeDecodeError`.

**(c)** `b'\xc0\xaf'` decodes to no Unicode character(s): `0xC0` is an invalid UTF-8 lead byte (it would encode an overlong two-byte sequence), so UTF-8 decoding fails.

### (train_bpe_tinystories) BPE Training on TinyStories

**(a)** With 6 worker processes, `train_bpe` trained the 10,000-entry vocabulary (256 byte tokens + 1 `<|endoftext|>` special token + 9,743 merges) in ~103 s; the run fit within the 16 GB RAM budget, though peak memory was not separately logged. The longest tokens are 15 bytes long: `' accomplishment'`, `' disappointment'`, and `' responsibility'` (each includes its leading space). This makes sense: TinyStories uses simple language, and BPE merges frequent whole words (with leading space) while rarely needing longer spans.

**(b)** Pre-tokenization dominates: the parallel regex pre-tokenization/counting pass over the 2.23 GB corpus took ~99.6 s out of ~103.5 s (~96% of wall-clock time), while the incremental merge bookkeeping took only ~4 s. The hotspot is applying the GPT-2 regex and counting pre-tokens (`re.finditer` / `Match.group` over ~536 million pre-token occurrences), not the merge loop.

### (train_bpe_expts_owt) BPE Training on OpenWebText

**(a)** With 6 worker processes, `train_bpe` trained the 32,000-entry vocabulary (256 byte tokens + 1 special token + 31,743 merges) in ~1,214 s (20.2 min) over 6,601,890 unique pre-tokens. The overall longest tokens are 64-byte mojibake/repeated-dash sequences (along with 48-byte em-dash tokens), reflecting byte-level merges on repeated punctuation and web artifacts; the longest natural-language word tokens are 19-byte words such as `' telecommunications'` and `' disproportionately'`. This makes sense: web text contains repeated punctuation/whitespace and encoding artifacts that BPE can merge into long runs, while real words top out around 19 bytes in this 32K vocabulary.

**(b)** Both are byte-level BPE tokenizers with `<|endoftext|>`, but TinyStories (10K) is trained on ~2.2 GB of simple children's stories (59,933 unique pre-tokens, ~1.7 min) whereas OpenWebText (32K) is trained on ~12 GB of diverse web text (6.6M unique pre-tokens, ~20 min); OpenWebText's larger, web-oriented vocabulary covers formal words, names, code, and punctuation and better compresses web text, while TinyStories' smaller vocabulary is skewed toward simple narrative words and compresses TinyStories well.

### (tokenizer_experiments) Experiments with Tokenizers

For these measurements I sampled 10 documents from each validation split (`TinyStoriesV2-GPT4-valid.txt` and `owt_valid.txt`, split on `<|endoftext|>`, random seed 0), and computed compression as total UTF-8 bytes of the sampled documents divided by the total number of token IDs produced. For TinyStories, the 1,861 token count is the sum of per-document `encode` counts (encoding the concatenated sample gives 1,860 tokens, leaving the 4.10 bytes/token ratio unchanged at two decimals).

**(a)**

| Dataset | Tokenizer | UTF-8 bytes | Tokens | Bytes/token |
|---|---|---:|---:|---:|
| TinyStories | TinyStories (10K) | 7,633 | 1,861 | 4.10 |
| OpenWebText | OpenWebText (32K) | 39,691 | 8,794 | 4.51 |

The TinyStories tokenizer achieves a compression ratio of **4.10 bytes/token** on the TinyStories sample, while the OpenWebText tokenizer achieves **4.51 bytes/token** on the OpenWebText sample.

**(b)** Tokenizing the OpenWebText sample with the TinyStories tokenizer gives 39,691 bytes → 12,236 tokens, or **3.24 bytes/token** (versus 4.51 bytes/token with the OpenWebText tokenizer, about 39% more tokens); qualitatively, it still encodes losslessly because it is byte-level, but it fragments web-specific/long/rare words and punctuation/code patterns into shorter subwords or raw bytes, substantially reducing compression.

**(c)** Measured single-process throughput on 1 MiB samples was about **1.52 MB/s** for the TinyStories tokenizer and **1.23 MB/s** for the OpenWebText tokenizer (roughly 1.2–1.5 × 10⁶ bytes/s; `encode_iterable` was similar at ~1.41 and ~1.14 MB/s). At ~1.2–1.5 MB/s, tokenizing the 825 GB Pile dataset (825 × 10⁹ bytes) single-threaded would take roughly 5.5–6.9 × 10⁵ s, or **~150–190 hours (~6–8 days)**.

**(d)** `uint16` is appropriate because both vocabularies have fewer than 2¹⁶ = 65,536 entries (10,000 and 32,000 including the special token, so max token IDs are 9,999 and 31,999), meaning every token ID fits in an unsigned 16-bit integer; this uses 2 bytes per token (half the storage of `uint32`) while `uint8` (max 255) would be too small. For this run we encoded the TinyStories train and valid splits into flat `uint16` arrays (`data/tinystories_train.npy`, 541,229,347 tokens / 1.1 GB; `data/tinystories_valid.npy`, 5,465,883 tokens / 11 MB), loaded with `mmap_mode="r"`; OWT arrays were deferred as a scope choice.

---

## 3. Transformer Language Model Architecture

### (transformer_accounting) Transformer LM Resource Accounting

Throughout this problem, FLOPs count only matrix multiplications (using `2 m n p` FLOPs for an `m × n` by `n × p` product) for a single sequence of `T = context_length` tokens (batch size 1). Elementwise operations, softmax, RMSNorm, RoPE, SiLU, residuals, and the embedding lookup are not matrix multiplies and are excluded.

**(a)** For vocabulary `V`, `L` layers, model dimension `d`, and FFN dimension `d_ff`, the parameter count is

`N = 2 V d + L (4 d² + 3 d d_ff + 2 d) + d`,

accounting for the token embedding and untied LM head (`2Vd`), per-layer Q/K/V/O projections (`4d²`), SwiGLU weights (`3 d d_ff`), and two RMSNorm gains (`2d`), plus the final RMSNorm gain (`d`). For `V = 50,257`, `d = 1,600`, `L = 48`, and `d_ff = 4,288`, this gives `80,411,200 + 48(30,825,600) + 1,600 = 1,640,452,800` trainable parameters (about 1.64B). At 4 bytes per single-precision parameter, loading the model requires `6,561,811,200` bytes, i.e. about **6.56 GB (6.11 GiB)**.

**(b)** With `T = 1,024`, `d = 1,600`, `d_ff = 4,288`, `V = 50,257`, and `L = 48`, one forward pass uses the following matrix multiplies:

| Matrix multiply | Formula | FLOPs per layer | FLOPs (48 layers) |
|---|---|---:|---:|
| Q, K, V projections | `3 × 2 T d² = 6 T d²` | 15,728,640,000 | 754,974,720,000 |
| Output projection | `2 T d²` | 5,242,880,000 | 251,658,240,000 |
| Attention scores `Q Kᵀ` | `2 T² d` (across 25 heads) | 3,355,443,200 | 161,061,273,600 |
| Attention weighted sum `softmax(·) V` | `2 T² d` (across 25 heads) | 3,355,443,200 | 161,061,273,600 |
| FFN `w1` and `w3` up-projections | `2 × 2 T d d_ff = 4 T d d_ff` | 28,101,836,800 | 1,348,888,166,400 |
| FFN `w2` down-projection | `2 T d d_ff` | 14,050,918,400 | 674,444,083,200 |
| LM head | `2 T d V` (once, not per layer) | — | 164,682,137,600 |

This is `L(8 T d² + 4 T² d + 6 T d d_ff) + 2 T d V` = **3,516,769,894,400 FLOPs**, or about **3.52 × 10¹² FLOPs (3.52 TFLOPs)** per forward pass.

**(c)** The SwiGLU FFN dominates the forward pass at about **57.5%** of FLOPs, followed by the four attention projections (`Q`, `K`, `V`, `O`) at about **28.6%**; the attention score and weighted-sum matmuls take only about **4.6% each** (9.2% combined) at context length 1,024, and the LM head about **4.7%**.

**(d)** Using the same assignment architecture (`V = 50,257`, `T = 1,024`, no biases, untied LM head) and `d_ff` rounded to the nearest multiple of 64 to `8/3 · d_model` gives `d_ff = 2,048` (small), `2,752` (medium), `3,392` (large), and the same `4,288` for XL. The FLOP breakdown as a proportion of each model's total forward-pass FLOPs is:

| Component | Small (12L, d=768) | Medium (24L, d=1024) | Large (36L, d=1280) | XL (48L, d=1600) |
|---|---:|---:|---:|---:|
| Q/K/V/O projections | 19.88% | 24.83% | 27.32% | 28.62% |
| Attention scores `Q Kᵀ` | 6.63% | 6.21% | 5.46% | 4.58% |
| Attention weighted sum | 6.63% | 6.21% | 5.46% | 4.58% |
| SwiGLU FFN | 39.76% | 50.05% | 54.30% | 57.53% |
| LM head | 27.10% | 12.70% | 7.45% | 4.68% |
| **Total FLOPs** | **0.292 TFLOPs** | **0.830 TFLOPs** | **1.769 TFLOPs** | **3.517 TFLOPs** |

As the model gets larger, the FFN and attention projections scale as `O(L d²)` and therefore take a larger share of FLOPs (FFN 39.8% → 50.1% → 54.3% → 57.5%; projections 19.9% → 24.8% → 27.3% → 28.6%), whereas the `O(L T² d)` attention score/weighted-sum matmuls and the `O(T d V)` LM head grow more slowly with model width and take proportionally less (attention scores 6.6% → 6.2% → 5.5% → 4.6% each; LM head 27.1% → 12.7% → 7.4% → 4.7%).

**(e)** Increasing GPT-2 XL's context length from 1,024 to 16,384 scales the `T × d`-dependent terms by 16× and the `T² × d` attention-score terms by 16² = 256×, raising total forward-pass FLOPs from about **3.52 × 10¹² to 1.34 × 10¹⁴ (~133.6 TFLOPs), an increase of about 38×**. Consequently the attention score and weighted-sum matmuls jump from 4.58% each to about **30.87% each** (61.7% combined), while the FFN falls from 57.53% to 24.24%, the Q/K/V/O projections from 28.62% to 12.06%, and the LM head from 4.68% to 1.97%.

---

## 4. Training a Transformer LM

### (learning_rate_tuning) Tuning the Learning Rate

On the toy SGD example over 10 iterations, `lr = 1e1` decays smoothly and much faster than the default `lr = 1` (26.27 → 3.10 in one run), while `lr = 1e2` decays fastest: the first step overshoots and flips the weights while leaving the loss unchanged, after which the loss reaches essentially 0 within a few iterations. In contrast, `lr = 1e3` diverges, with the loss exploding from 26.27 to about 6.9 × 10¹⁹ after 10 iterations.

### (adamw_accounting) Resource Accounting for Training with AdamW

Throughout this problem all tensors are float32 (4 bytes each). Let `B = batch_size`, `T = context_length`, `V = vocab_size`, `L = num_layers`, `d = d_model`, `h = num_heads`, and, as specified, `d_ff = 8/3 · d`.

**(a)** The number of parameters is

`N = Vd + L(4d² + 3 d d_ff + 2d) + d + Vd = 2Vd + L(4d² + 3 d d_ff + 2d) + d`.

Here `Vd` is the token embedding, the other `Vd` is the untied LM head, per layer `4d²` are the Q/K/V/O projections, `3 d d_ff` are the SwiGLU weights (`W1`, `W3` are `d × d_ff`; `W2` is `d_ff × d`), and `2d` are the two RMSNorm gains, plus `d` for the final RMSNorm. Substituting `d_ff = 8/3 · d` gives

`N = 2Vd + L(12d² + 2d) + d`.

The memory components are:

| Component | Memory (bytes) |
|---|---:|
| Parameters | `4N` |
| Gradients | `4N` |
| Optimizer state (`m` and `v`, each fp32 per parameter) | `8N` |
| Activations | `4A` |
| **Total peak memory** | **`16N + 4A`** |

For activations, counting one saved fp32 tensor per output of the operations listed in the problem:

| Activation | Floats |
|---|---:|
| Per block: RMSNorm outputs (2) | `2 B T d` |
| Per block: Q, K, V projection outputs (3) | `3 B T d` |
| Per block: `Q Kᵀ` scores and softmax weights | `2 B h T²` |
| Per block: weighted sum of values (concatenated heads) | `B T d` |
| Per block: attention output projection | `B T d` |
| Per block: SwiGLU `W1`, `W3`, SiLU, elementwise product | `4 B T d_ff` |
| Per block: SwiGLU `W2` output | `B T d` |
| **Per block subtotal (repeated `L` times)** | **`8 B T d + 4 B T d_ff + 2 B h T²`** |
| Final RMSNorm | `B T d` |
| Output embedding (LM-head logits) | `B T V` |
| Cross-entropy on logits (log-softmax buffer) | `B T V` |

Therefore

`A = L(8 B T d + 4 B T d_ff + 2 B h T²) + B T d + 2 B T V`

`  = B T [ L((56/3) d + 2 h T) + d + 2 V ]` floats,

using `8d + 4(8/3)d = 56/3 d`. The total peak memory is thus

`M_peak = 16N + 4A`

`       = 16[2Vd + L(12d² + 2d) + d] + 4 B T [L((56/3)d + 2hT) + d + 2V]` bytes.

This assumes parameters, activations, gradients, and the two moment buffers are all resident simultaneously (as at the end of the backward pass before the optimizer step), and ignores small scalar step counters, allocator overhead, and temporary workspaces.

**(b)** For GPT-2 XL, `V = 50,257`, `T = 1,024`, `L = 48`, `d = 1,600`, `h = 25`, and the problem's exact `d_ff = 8/3 × 1,600` (this differs slightly from the rounded 4,288 used in Section 3). Then

`N = 2(50,257)(1,600) + 48(12(1,600)² + 2(1,600)) + 1,600 = 1,635,537,600`.

The static memory is `4N = 6,542,150,400` bytes for parameters, the same `6,542,150,400` bytes for gradients, and `8N = 13,084,300,800` bytes for AdamW's two moments, for a total of `16N = 26,168,601,600` bytes (about 26.17 GB, or 24.37 GiB).

The activations are

`A = B × 1,024 × [48((56/3)(1,600) + 2(25)(1,024)) + 1,600 + 2(50,257)] = 4,089,153,536 · B` floats,

so `4A = 16,356,614,144 · B` bytes. Hence

`M_peak = 26,168,601,600 + 16,356,614,144 · B` bytes

`       ≈ 26.17 GB + 16.36 GB · B`  (or `24.37 GiB + 15.23 GiB · B`).

To fit in 80 GB (80 × 10⁹ bytes), `B ≤ (80,000,000,000 - 26,168,601,600) / 16,356,614,144 ≈ 3.29`, so the maximum integer batch size is **3**; `B = 3` uses about 75.24 GB while `B = 4` uses about 91.60 GB (the limit is still 3 if 80 GiB is used). Rounding `d_ff` to 4,288 changes these figures by less than 0.3% and does not change the maximum batch size. This is an analytical estimate that excludes runtime/allocator overhead, residual/backward intermediates, and other memory-saving or memory-costly implementation details.

**(c)** One AdamW step performs only elementwise operations over the `N` parameters and their `N`-sized gradient and moment tensors:

- first moment: `m ← β₁ m + (1 - β₁) g` uses `2` multiplications + `1` addition = `3` FLOPs per parameter;
- second moment: `v ← β₂ v + (1 - β₂) g²` uses `3` multiplications + `1` addition = `4` FLOPs per parameter;
- decoupled weight decay: `θ ← θ - α λ θ` uses `1` multiplication + `1` subtraction = `2` FLOPs per parameter;
- adaptive update: `θ ← θ - α_t m / (sqrt(v) + ε)` uses `sqrt`, `+ ε`, division, multiplication by `α_t`, and subtraction = `5` FLOPs per parameter.

The bias-correction factor `α_t = α sqrt(1 - β₂^t)/(1 - β₁^t)` is a scalar computed once per step (or parameter group), so the total is about **`14 N` FLOPs per AdamW step** (about `2.29 × 10¹⁰` FLOPs, or 22.9 GFLOPs, per step for GPT-2 XL). This is negligible compared with the forward and backward matrix multiplications.

**(d)** From Section 3(b), one forward pass of GPT-2 XL on a 1,024-token sequence takes `F = 3,516,769,894,400` FLOPs (using the rounded `d_ff = 4,288`; using exact `8/3 · d` changes this by less than 0.3%). With batch size 1,024, the forward pass takes `1,024 F ≈ 3.601 × 10¹⁵` FLOPs, and since the backward pass is assumed to take twice the forward pass, forward + backward takes `3 × 1,024 F ≈ 1.080 × 10¹⁶` FLOPs per step; adding the `14N ≈ 2.3 × 10¹⁰` FLOPs AdamW step is negligible.

Over 400,000 steps, training requires approximately

`400,000 × 1.080 × 10¹⁶ ≈ 4.32 × 10²¹` FLOPs.

At 50% MFU on one H100 with a theoretical peak of 495 TFLOP/s, the effective throughput is `0.5 × 495 × 10¹² = 2.475 × 10¹⁴` FLOP/s, so training would take

`4.32 × 10²¹ / (2.475 × 10¹⁴) ≈ 1.75 × 10⁷ s ≈ 4,850 hours ≈ 202 days`

on a single H100. (The common `6ND` approximation gives a similar ~4,630 hours; the difference comes from the quadratic attention-score FLOPs included in `F`.)

---

## Sections 5–7: Training, Decoding, and Experiments

The training system is implemented in `train.py`: it loads tokenized data with `np.load(..., mmap_mode="r")`, samples batches via `get_batch`, runs the Transformer with `cross_entropy`, clips gradients, updates with `AdamW`, follows a cosine LR schedule, validates periodically, writes JSONL metrics, and saves/resumes checkpoints. `generate.py` implements decoding with temperature and top-p sampling, and `model.py` holds `cross_entropy`, `gradient_clipping`, and checkpoint helpers. One low-resource TinyStories baseline run was completed for this writeup; OWT encoding/training and the optional ablation/LR-sweep experiments were deferred as a time-boxed scope choice.

### (experiment_log) Experiment Logging

Logging infrastructure: `train.py` writes `logs/tinystories.jsonl` with a `config` record (model/optimizer hyperparameters and seed), `train` records every 10 steps (`step`, `wall_time`, `lr`, `train_loss`, cumulative `tokens`, `tokens_per_sec`, `peak_vram_mb`), and `eval` records every 250 steps (`val_loss`, `perplexity`, `wall_time`). The experiment log is:

| Run | Purpose | Config / key hyperparameters | Final train loss | Final val loss | Wall-clock | Notes |
|---|---|---|---:|---:|---:|---|
| `tinystories_baseline` | Low-resource TinyStories baseline (40.96M tokens) | vocab 10,000; context 256; d_model 512; 4 layers; 16 heads; d_ff 1344; RoPE theta 10,000; effective batch 32 (micro 32, accum 1); 5,000 steps; lr 1e-3 → 1e-4 cosine, 200 warmup steps; AdamW betas (0.9, 0.95), eps 1e-8, weight decay 0.01; grad clip 1.0; seed 0 | 1.6893 | 1.6869 (ppl 5.40) | 1,981.8 s (33.0 min) | 22,696,448 params; ~20,680 tokens/s; peak VRAM 4,587 MB on RTX 4050 Laptop (6 GB); 40.96M tokens ≈ 7.6% of one TinyStories epoch; checkpoint `checkpoints/tinystories.pt` |

Loss curve (train and validation loss vs. optimizer step and wall-clock time):

![TinyStories training and validation loss curves](plots/loss_curves.png)

Selected validation milestones from `logs/tinystories.jsonl`:

| Step | Val loss | Perplexity | Wall-clock |
|---:|---:|---:|---:|
| 250 | 2.8763 | 17.75 | 1.7 min |
| 1,000 | 2.1758 | 8.81 | 6.6 min |
| 2,000 | 1.9447 | 6.99 | 13.2 min |
| 3,000 | 1.8107 | 6.11 | 19.8 min |
| 4,000 | 1.7249 | 5.61 | 26.4 min |
| 5,000 | 1.6869 | 5.40 | 33.0 min |

The run used the full 40.96M-token low-resource budget and reached a final validation loss of **1.6869** (below the handout's low-resource target of 2.00).

### (generate) Generate Text

Prompt: `"Once upon a time"`; decoder settings: temperature `0.8`, top-p `0.95`, maximum 256 new tokens (stopping at `<|endoftext|>` if sampled); checkpoint `checkpoints/tinystories.pt`. Generated sample (also saved in `samples/generated.txt`):

> Once upon a time, there was a little boy named Tim. Tim loved to play with his toys and run around in the kitchen. One day, Tim found a big stove in the kitchen. He was very happy and wanted to show his mom.
> Tim ran to his mom and said, "Mom, look! I found a big stove in the kitchen!" His mom looked at the stove and said, "That is a big stove, Tim. It will be safe soon."
> But Tim did not know what an stove was. He asked his mom, "Mom, what is it?" His mom said, "It is not for cooking. It is for mom. We must wait until it is dark outside."
> Tim was sad, but he had an idea. He went to the stove and got a big spoon. He poured the big spoon into the pot. Then, he closed the stove and left the stove. Tim was happy and not anxious anymore. He knew his mom was right.

The output is a coherent, grammatical simple children's story with a character, setting, and resolved mini-plot, despite minor local errors ("an stove", "for mom"). Quality is affected by (i) decoding settings: higher temperature makes sampling noisier while lower temperature is more repetitive, and top-p 0.95 truncates the low-probability tail to preserve coherence; (ii) the training budget and model size (40.96M tokens, 22.7M parameters), which limit vocabulary/grammar mastery; and (iii) prompt choice/style matching the TinyStories training distribution.

