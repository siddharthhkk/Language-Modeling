import regex as re
import os
import heapq
import pickle
from collections import Counter
from multiprocessing import Pool
from typing import BinaryIO
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab
        self.merges = merges
        self.bytes_to_ids = {tid: tok_bytes for tok_bytes, tid in vocab.items()}
        self.merge_rank = {pair: rank for rank, pair in enumerate(merges)}

        self.special_tokens = special_tokens or []
        self.special_tokens_to_ids = {}
        for token in self.special_tokens:
            tok_bytes = token.encode('utf-8')
            if tok_bytes not in self.bytes_to_ids:
                new_id = len(self.vocab)
                self.vocab[new_id] = tok_bytes
                self.bytes_to_ids[tok_bytes] = new_id
            self.special_tokens_to_ids[token] = self.bytes_to_ids[tok_bytes]

        if self.special_tokens:
            sorted_tokens = sorted(self.special_tokens, key=len, reverse=True)
            escaped_tokens = [re.escape(s) for s in sorted_tokens]
            self.special_pattern = re.compile('(' + '|'.join(escaped_tokens) + ')')
        else: self.special_pattern = None


    def _encode_chunks(self, chunk):
        raw_bytes = chunk.encode('utf-8')
        tokens = [bytes([b]) for b in raw_bytes]
        while True:
            best_pair = None 
            best_rank = None
            for a, b in zip(tokens, tokens[1:]):
                rank = self.merge_rank.get((a, b))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = (a, b)
            if best_pair is None: break
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i+1 < len(tokens) and tokens[i] == best_pair[0] and tokens[i+1] == best_pair[1]:
                    new_tokens.append(best_pair[0] + best_pair[1])
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
        return [self.bytes_to_ids[t] for t in tokens]

    def encode(self, text):
        if self.special_pattern is None:
            ids = []
            chunks = re.findall(PAT, text)
            for c in chunks:
                ids.extend(self._encode_chunks(c))
            return ids
        else:
            ids = []
            for piece in self.special_pattern.split(text):
                if not piece: continue
                if piece in self.special_tokens_to_ids:
                    ids.append(self.special_tokens_to_ids[piece])
                else:
                    chunks = re.findall(PAT, piece)
                    for c in chunks:
                        ids.extend(self._encode_chunks(c))
            return ids


    def decode(self, ids):
        word_bytes = b''.join(self.vocab[i] for i in ids)
        word = word_bytes.decode('utf-8', errors='replace') 
        return word
        

    def encode_iterable(self, iter):
        buffer = ''
        for chunk in iter:
            buffer += chunk

            cut = None
            for i in range(len(buffer) - 1, 0, -1):
                if buffer[i].isspace() and not buffer[i - 1].isspace():
                    cut = i
                    break
            if cut is not None:
                piece = buffer[:cut]
                buffer = buffer[cut:]
                yield from self.encode(piece)
        if buffer:
            yield from self.encode(buffer)  


    def save(self, filepath: str) -> None:
        data = {
            "vocab": self.vocab,
            "merges": self.merges,
            "special_tokens": self.special_tokens,
        }
        with open(filepath, "wb") as f:
            pickle.dump(data, f)

    @classmethod
    def load(cls, filepath: str) -> "Tokenizer":
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        return cls(
            vocab=data["vocab"],
            merges=data["merges"],
            special_tokens=data.get("special_tokens"),
        )




def get_initial_pair_counts(corpus_words):
    pair_counts = {}
    for chunk in corpus_words:
        tokens = list(chunk.encode('utf-8'))
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            pair_counts[pair] = pair_counts.get(pair, 0) + corpus_words[chunk]  #as a chunk can have multiple occurence(so store that chunk freq, not just + 1)
    return pair_counts


def adjacent_pair_counts(tokens):
    counts = {}
    for pair in zip(tokens, tokens[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts



class MaxBytes:
    __slots__ = ("val",)
    def __init__(self, val: bytes):
        self.val = val
    def __lt__(self, other: "MaxBytes") -> bool:
        return self.val > other.val  # Reverse comparison


def _pretokenize_chunk(args: tuple[str, int, int, list[str]]) -> Counter[str]:
    input_path, start, end, special_tokens = args
    with open(input_path, 'rb') as f:
        f.seek(start)
        text = f.read(end - start).decode('utf-8', errors='replace')

    if not special_tokens:
        segments = [text]
    else:
        sorted_specials = sorted(special_tokens, key=len, reverse=True)
        pattern = '|'.join(re.escape(s) for s in sorted_specials)
        segments = re.split(pattern, text)

    pat_compiled = re.compile(PAT)
    counts: Counter[str] = Counter()
    for s in segments:
        if not s:
            continue
        for match in pat_compiled.finditer(s):
            counts[match.group(0)] += 1
    return counts
def find_chunk_boundaries(file: BinaryIO, desired_num_chunks: int, split_special_token: bytes) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))
    

def train_bpe(input_path: str, vocab_size: int, special_tokens: list, num_processes=1)-> tuple:
    vocab = {}  # token id to byte mapping
    merges = []
    for i in range(256):
        vocab[i] = i.to_bytes()
    itr = 256
    for tok in special_tokens:
        vocab[itr] = tok.encode('utf-8')
        itr+=1

    # spliting on special tokens
    sorted_specials = sorted(special_tokens, key= lambda p: len(p), reverse=True)
    pattern = '|'.join(re.escape(s) for s in sorted_specials)
    

    # now making chunks with segments(segments splits at special_tokens)

    if num_processes <= 1 or not sorted_specials:
        with open(input_path, 'r', encoding='utf-8') as f:
            text = f.read()

        segments = [text] if not sorted_specials else re.split(pattern, text)
        pat_compiled = re.compile(PAT)
        corpus_words = {}   #for chunk to freq mapping (to have unique chunks)
        for s in segments:
            if not s:
                continue
            for match in pat_compiled.finditer(s):
                c = match.group(0)
                corpus_words[c] = corpus_words.get(c, 0) + 1


    else:
        file_size = os.path.getsize(input_path)
        num_tasks = max(num_processes * 4, file_size // (64 * 1024 * 1024))

        split_token_bytes = sorted_specials[0].encode('utf-8')
        with open(input_path, 'rb') as f:
            boundaries = find_chunk_boundaries(f, num_tasks, split_token_bytes)

        tasks = [
            (input_path, start, end, special_tokens)
            for start, end in zip(boundaries[:-1], boundaries[1:])
            if end > start
        ]

        total_counts: Counter[str] = Counter()
        with Pool(processes=num_processes) as pool:
            for chunk_counter in pool.imap_unordered(_pretokenize_chunk, tasks, chunksize=1):
                total_counts.update(chunk_counter)
        corpus_words = dict(total_counts)
        del total_counts
    print("unique chunks:", len(corpus_words))

    # index chunks
    chunk_idx = {}
    cidx=0
    for c, _ in corpus_words.items():
        chunk_idx[cidx] = c
        cidx+=1


    chunk_tokens = {}    # chunkidx to tokens mapping
    for idx, c in chunk_idx.items():
        chunk_tokens[idx] = list(c.encode('utf-8'))


    # pair to its chunk idx!!
    pair_chunk_idx = {}
    for idx, tokens in chunk_tokens.items():
        for i in range(len(tokens) - 1):
            pair = (tokens[i], tokens[i + 1])
            if pair not in pair_chunk_idx:
                pair_chunk_idx[pair] = set()
            pair_chunk_idx[pair].add(idx)



    # making the heap to deal with tie breaker!!
    pair_counts = get_initial_pair_counts(corpus_words)

    max_heap = []
    for pair, count in pair_counts.items():
        heapq.heappush(max_heap, (-count, MaxBytes((vocab[pair[0]], vocab[pair[1]])), pair))
    #hi = heapq.heappop(max_heap) #top pair!!

    while len(vocab) < vocab_size:
        # pop the top pair and creating a new token out of it
        stale = True
        if not max_heap:
            print('heap is empty')
            break

        while stale and max_heap:
            cnt, max_bytes, pair = heapq.heappop(max_heap)
            if -cnt == pair_counts.get(pair, 0) and pair_counts.get(pair, 0) > 0:
                stale = False
            
        if stale: break

        new_ID = len(vocab)
        new_bytes = vocab[pair[0]] + vocab[pair[1]]
        vocab[new_ID] = new_bytes


        merges.append((vocab[pair[0]], vocab[pair[1]]))


        #now updating the affected chunks token lists
        affected_pairs = set()
        for chunk_id in list(pair_chunk_idx[pair]).copy():  #for each of the chunk_id from that pair we merged(got from pair to chunk_idx dict), we update the chunkid to token dict.
            tokens = chunk_tokens[chunk_id]     
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i+1 < len(tokens) and tokens[i] == pair[0] and tokens[i+1] == pair[1]:
                    new_tokens.append(new_ID)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            chunk_tokens[chunk_id] = new_tokens


            old_counts = adjacent_pair_counts(tokens)
            new_counts = adjacent_pair_counts(new_tokens)
            chunks_freq = corpus_words[chunk_idx[chunk_id]]
            
            affected_pairs.update(old_counts)
            affected_pairs.update(new_counts)

            for p, m in old_counts.items():
                pair_counts[p] -= m * chunks_freq
                if pair_counts[p] == 0: del pair_counts[p]

                pair_chunk_idx[p].remove(chunk_id)
                if not pair_chunk_idx[p]: del pair_chunk_idx[p]
            for p, m in new_counts.items():
                pair_counts[p] = pair_counts.get(p, 0) + m * chunks_freq


                if p not in pair_chunk_idx:
                    pair_chunk_idx[p] = set()
                pair_chunk_idx[p].add(chunk_id)

        for p in affected_pairs:
            if pair_counts.get(p, 0) > 0:
                heapq.heappush(max_heap, (-pair_counts[p], MaxBytes((vocab[p[0]], vocab[p[1]])), p))
    
    return (vocab, merges)
