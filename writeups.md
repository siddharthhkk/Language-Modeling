# Section 2: Tokenizer

Results below use the implementation in `cs336_basics/tokenizer.py`, the training driver in `cs336_basics/train_tokenizer.py`, and the trained artifacts in `cs336_basics/data/`.

### Problem (unicode1): Understanding Unicode

**(a)** `chr(0)` returns the null character U+0000 (written `'\x00'` in Python), the Unicode NUL code point.

**(b)** `repr(chr(0))` displays the escaped representation `'\x00'`, whereas `print(chr(0))` emits the actual NUL character, which has no visible glyph and therefore prints as nothing (followed by `print`'s newline).

**(c)** Python stores an embedded NUL as an ordinary one-character string and `print` hides it, but many C-based APIs, terminals, and text tools treat U+0000 as a string terminator or drop/mishandle it, so embedded NULs can truncate or corrupt text when passed outside Python.

### Problem (unicode2): Unicode Encodings

**(a)** UTF-8 is ASCII-compatible and uses one byte per ASCII character (versus two bytes per UTF-16 code unit and four per UTF-32 code point), uses a compact variable-length 1–4 byte encoding for all Unicode, has no endianness/BOM ambiguity, and is the dominant encoding on the web; for example, `"hello"` is 5 bytes in UTF-8, 10 in UTF-16, and 20 in UTF-32. Training byte-level BPE on UTF-8 therefore avoids the bloat and many zero bytes of UTF-16/UTF-32 while still supporting all of Unicode without out-of-vocabulary tokens.

**(b)** For example, the input byte string `b'\xc3\xa9'` is the UTF-8 encoding of `"é"` and should decode to `"é"`. The function is wrong because it decodes each byte separately: `b'\xc3'` is a two-byte lead byte that must be decoded together with the continuation byte `b'\xa9'`, so `bytes([0xc3]).decode("utf-8")` raises `UnicodeDecodeError`.

**(c)** `b'\xc0\xaf'` decodes to no Unicode character(s): `0xC0` is an invalid UTF-8 lead byte (it would encode an overlong two-byte sequence), so UTF-8 decoding fails.

### Problem (train_bpe_tinystories): BPE Training on TinyStories

**(a)** With 6 worker processes, `train_bpe` trained the 10,000-entry vocabulary (256 byte tokens + 1 `<|endoftext|>` special token + 9,743 merges) in ~102 s. The longest tokens are 15 bytes long: `' accomplishment'`, `' disappointment'`, and `' responsibility'` (each includes its leading space);

**(b)** Pre-tokenization dominates: the parallel regex pre-tokenization/counting pass over the 2.23 GB corpus took ~99.6 s out of ~101.8 s (~98% of wall-clock time), while the incremental merge bookkeeping took only ~2 s. The hotspot is applying the GPT-2 regex and counting pre-tokens (`re.finditer` / `Match.group` over ~536 million pre-token occurrences), not the merge loop.

### Problem (train_bpe_expts_owt): BPE Training on OpenWebText

**(a)** With 6 worker processes, `train_bpe` trained the 32,000-entry vocabulary (256 byte tokens + 1 special token + 31,743 merges) in ~1214 s (20.2 min) over 6,601,890 unique pre-tokens.(the longest natural-language tokens are 19-byte words such as `' telecommunications'` and `' disproportionately'`).

**(b)** Both are byte-level BPE tokenizers with `<|endoftext|>`, but TinyStories (10K) is trained on ~2.2 GB of simple children's stories (59,933 unique pre-tokens, ~1.7 min) whereas OpenWebText (32K) is trained on ~12 GB of diverse web text (6.6M unique pre-tokens, ~20 min); OpenWebText's larger, web-oriented vocabulary covers formal words, names, code, and punctuation and better compresses web text, while TinyStories' smaller vocabulary is skewed toward simple narrative words and compresses TinyStories well.

### Problem (tokenizer_experiments): Experiments with tokenizers

For these measurements I sampled 10 documents from each validation split (`TinyStoriesV2-GPT4-valid.txt` and `owt_valid.txt`, split on `<|endoftext|>`, random seed 0), and computed compression as total UTF-8 bytes of the sampled documents divided by the total number of token IDs produced.

**(a)**

| Dataset | Tokenizer | UTF-8 bytes | Tokens | Bytes/token |
|---|---|---:|---:|---:|
| TinyStories | TinyStories (10K) | 7,633 | 1,861 | 4.10 |
| OpenWebText | OpenWebText (32K) | 39,691 | 8,794 | 4.51 |

The TinyStories tokenizer achieves a compression ratio of **4.10 bytes/token** on the TinyStories sample, while the OpenWebText tokenizer achieves **4.51 bytes/token** on the OpenWebText sample.

**(b)** Tokenizing the OpenWebText sample with the TinyStories tokenizer gives 39,691 bytes → 12,236 tokens, or **3.24 bytes/token** (versus 4.51 bytes/token with the OpenWebText tokenizer, about 39% more tokens); qualitatively, it still encodes losslessly because it is byte-level, but it fragments web-specific/long/rare words and punctuation/code patterns into shorter subwords or raw bytes, substantially reducing compression.

**(c)** Measured single-process throughput on 1 MiB samples was about **1.52 MB/s** for the TinyStories tokenizer and **1.23 MB/s** for the OpenWebText tokenizer (roughly 1.2–1.5 × 10⁶ bytes/s; `encode_iterable` was similar at ~1.41 and ~1.14 MB/s). At ~1.2–1.5 MB/s, tokenizing the 825 GB Pile dataset (825 × 10⁹ bytes) single-threaded would take roughly 5.5–6.9 × 10⁵ s, or **~150–190 hours (~6–8 days)**.

**(d)** `uint16` is appropriate because both vocabularies have fewer than 2¹⁶ = 65,536 entries (10,000 and 32,000 including the special token, so max token IDs are 9,999 and 31,999), meaning every token ID fits in an unsigned 16-bit integer; this uses 2 bytes per token (half the storage of `uint32`) while `uint8` (max 255) would be too small.
