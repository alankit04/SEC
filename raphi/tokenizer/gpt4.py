"""GPT-4 (cl100k_base) tokenizer rebuilt on RegexTokenizer from tiktoken's merge ranks."""
from __future__ import annotations

from .bpe import GPT4_SPLIT_PATTERN, RegexTokenizer, render_token

GPT4_SPECIAL_TOKENS = {
    "<|endoftext|>": 100257,
    "<|fim_prefix|>": 100258,
    "<|fim_middle|>": 100259,
    "<|fim_suffix|>": 100260,
    "<|endofprompt|>": 100276,
}


def bpe(mergeable_ranks: dict[bytes, int], token: bytes, max_rank: int | None = None) -> list[bytes]:
    """Run BPE on ``token`` using only merges with rank below ``max_rank``."""
    parts = [bytes([b]) for b in token]
    while True:
        min_idx = None
        min_rank = None
        for i, pair in enumerate(zip(parts[:-1], parts[1:])):
            rank = mergeable_ranks.get(pair[0] + pair[1])
            if rank is not None and (min_rank is None or rank < min_rank):
                min_idx = i
                min_rank = rank
        if min_rank is None or (max_rank is not None and min_rank >= max_rank):
            break
        assert min_idx is not None
        parts = parts[:min_idx] + [parts[min_idx] + parts[min_idx + 1]] + parts[min_idx + 2:]
    return parts


def recover_merges(mergeable_ranks: dict[bytes, int]) -> dict[tuple[int, int], int]:
    """Reconstruct the ``(rank0, rank1) -> rank`` merge tree from tiktoken ranks."""
    merges: dict[tuple[int, int], int] = {}
    for token, rank in mergeable_ranks.items():
        if len(token) == 1:
            continue
        pair = tuple(bpe(mergeable_ranks, token, max_rank=rank))
        if len(pair) != 2:
            raise ValueError(f"token rank {rank} does not split into exactly two parts: {pair!r}")
        ix0 = mergeable_ranks[pair[0]]
        ix1 = mergeable_ranks[pair[1]]
        merges[(ix0, ix1)] = rank
    return merges


class GPT4Tokenizer(RegexTokenizer):
    """Pretrained cl100k_base tokenizer; token-for-token identical to tiktoken."""

    def __init__(self) -> None:
        super().__init__(pattern=GPT4_SPLIT_PATTERN)
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        mergeable_ranks: dict[bytes, int] = enc._mergeable_ranks
        self.merges = recover_merges(mergeable_ranks)
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for (p0, p1), idx in self.merges.items():
            vocab[idx] = vocab[p0] + vocab[p1]
        self.vocab = vocab
        self.byte_shuffle = {i: mergeable_ranks[bytes([i])] for i in range(256)}
        self.inverse_byte_shuffle = {v: k for k, v in self.byte_shuffle.items()}
        self.register_special_tokens(GPT4_SPECIAL_TOKENS)

    def _encode_chunk(self, text_bytes: bytes) -> list[int]:
        """Permute raw bytes into tiktoken's byte ranks, then merge."""
        shuffled = bytes(self.byte_shuffle[b] for b in text_bytes)
        return super()._encode_chunk(shuffled)

    def decode(self, ids: list[int]) -> str:
        """Decode ids, undoing the byte permutation for regular tokens."""
        part_bytes: list[bytes] = []
        for idx in ids:
            if idx in self.vocab:
                part_bytes.append(bytes(self.inverse_byte_shuffle[b] for b in self.vocab[idx]))
            elif idx in self.inverse_special_tokens:
                part_bytes.append(self.inverse_special_tokens[idx].encode("utf-8"))
            else:
                raise ValueError(f"invalid token id: {idx}")
        return b"".join(part_bytes).decode("utf-8", errors="replace")

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        raise NotImplementedError("pretrained, not trainable")

    def save(self, file_prefix: str) -> None:
        raise NotImplementedError("pretrained, not trainable")

    def load(self, model_file: str) -> None:
        raise NotImplementedError("pretrained, not trainable")

    def save_vocab(self, vocab_file: str) -> None:
        """Write a human-readable vocab (real byte values, merge parents shown)."""
        vocab = {idx: bytes([self.inverse_byte_shuffle[idx]]) for idx in range(256)}
        for (p0, p1), idx in self.merges.items():
            vocab[idx] = vocab[p0] + vocab[p1]
        inverted_merges = {idx: pair for pair, idx in self.merges.items()}
        with open(vocab_file, "w", encoding="utf-8") as f:
            for idx, token in vocab.items():
                s = render_token(token)
                if idx in inverted_merges:
                    idx0, idx1 = inverted_merges[idx]
                    s0 = render_token(vocab[idx0])
                    s1 = render_token(vocab[idx1])
                    f.write(f"[{s0}][{s1}] -> [{s}] {idx}\n")
                else:
                    f.write(f"[{s}] {idx}\n")
