"""Byte-level BPE tokenizers (minbpe-compatible): helpers, base class, Basic and Regex.

Follows Karpathy's "Let's build the GPT Tokenizer" / minbpe ``base.py``, ``basic.py``
and ``regex.py``.
"""
from __future__ import annotations

import unicodedata
from collections import Counter
from typing import Callable

import regex as re

GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""


def get_stats(
    ids: list[int], counts: dict[tuple[int, int], int] | None = None, weight: int = 1
) -> dict[tuple[int, int], int]:
    """Count consecutive pairs in ``ids`` (each occurrence adds ``weight``); update ``counts`` in place if given."""
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + weight
    return counts


def merge(ids: list[int], pair: tuple[int, int], idx: int) -> list[int]:
    """Replace every non-overlapping occurrence of ``pair`` (left to right) with ``idx``."""
    newids: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids


def replace_control_characters(s: str) -> str:
    """Escape Unicode control-category ("C*") characters as ``\\uXXXX``."""
    chars: list[str] = []
    for ch in s:
        if unicodedata.category(ch)[0] != "C":
            chars.append(ch)
        else:
            chars.append(f"\\u{ord(ch):04x}")
    return "".join(chars)


def render_token(t: bytes) -> str:
    """Render a token's bytes as printable text (for the .vocab file only)."""
    return replace_control_characters(t.decode("utf-8", errors="replace"))


class Tokenizer:
    """Base class for byte-level BPE tokenizers."""

    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.pattern: str = ""
        self.special_tokens: dict[str, int] = {}
        self.vocab: dict[int, bytes] = self._build_vocab()

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Learn ``vocab_size - 256`` merges from ``text``."""
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        """Encode a string into token ids."""
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        """Decode token ids into a string."""
        raise NotImplementedError

    def _build_vocab(self) -> dict[int, bytes]:
        """Build id -> bytes from the 256 base bytes, merges, and special tokens."""
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for (p0, p1), idx in self.merges.items():
            vocab[idx] = vocab[p0] + vocab[p1]
        for special, idx in self.special_tokens.items():
            vocab[idx] = special.encode("utf-8")
        return vocab

    def save(self, file_prefix: str) -> None:
        """Write ``{prefix}.model`` (loadable) and ``{prefix}.vocab`` (human-readable)."""
        model_file = file_prefix + ".model"
        with open(model_file, "w", encoding="utf-8") as f:
            f.write("minbpe v1\n")
            f.write(f"{self.pattern}\n")
            f.write(f"{len(self.special_tokens)}\n")
            for special, idx in self.special_tokens.items():
                f.write(f"{special} {idx}\n")
            for idx1, idx2 in self.merges:
                f.write(f"{idx1} {idx2}\n")

        vocab_file = file_prefix + ".vocab"
        inverted_merges = {idx: pair for pair, idx in self.merges.items()}
        with open(vocab_file, "w", encoding="utf-8") as f:
            for idx, token in self.vocab.items():
                s = render_token(token)
                if idx in inverted_merges:
                    idx0, idx1 = inverted_merges[idx]
                    s0 = render_token(self.vocab[idx0])
                    s1 = render_token(self.vocab[idx1])
                    f.write(f"[{s0}][{s1}] -> [{s}] {idx}\n")
                else:
                    f.write(f"[{s}] {idx}\n")

    def load(self, model_file: str) -> None:
        """Restore pattern, special tokens and merges from a ``.model`` file."""
        if not model_file.endswith(".model"):
            raise ValueError(f"expected a .model file, got {model_file!r}")
        merges: dict[tuple[int, int], int] = {}
        special_tokens: dict[str, int] = {}
        idx = 256
        with open(model_file, "r", encoding="utf-8") as f:
            version = f.readline().strip()
            if version != "minbpe v1":
                raise ValueError(f"unsupported model version {version!r}; expected 'minbpe v1'")
            self.pattern = f.readline().strip()
            num_special = int(f.readline().strip())
            for _ in range(num_special):
                special, special_idx = f.readline().strip().split()
                special_tokens[special] = int(special_idx)
            for line in f:
                idx1, idx2 = map(int, line.split())
                merges[(idx1, idx2)] = idx
                idx += 1
        self.merges = merges
        self.special_tokens = special_tokens
        self.vocab = self._build_vocab()


class BasicTokenizer(Tokenizer):
    """Byte-level BPE trained directly on the raw UTF-8 byte stream."""

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Learn up to ``vocab_size - 256`` merges; stops early if no pairs remain."""
        if vocab_size < 256:
            raise ValueError(f"vocab_size must be >= 256, got {vocab_size}")
        num_merges = vocab_size - 256
        ids = list(text.encode("utf-8"))
        merges: dict[tuple[int, int], int] = {}
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for i in range(num_merges):
            stats = get_stats(ids)
            if not stats:
                break
            pair = max(stats, key=stats.get)
            idx = 256 + i
            ids = merge(ids, pair, idx)
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
            if verbose:
                print(
                    f"merge {i + 1}/{num_merges}: {pair} -> {idx} "
                    f"({vocab[idx]!r}) had {stats[pair]} occurrences"
                )
        self.merges = merges
        self.vocab = vocab

    def encode(self, text: str) -> list[int]:
        """Encode text by repeatedly applying the lowest-rank available merge."""
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode ids to text (invalid UTF-8 becomes U+FFFD)."""
        text_bytes = b"".join(self.vocab[idx] for idx in ids)
        return text_bytes.decode("utf-8", errors="replace")


class RegexTokenizer(Tokenizer):
    """BPE where text is first split into regex chunks; merges never cross chunks."""

    def __init__(self, pattern: str | None = None) -> None:
        super().__init__()
        self.pattern = GPT4_SPLIT_PATTERN if pattern is None else pattern
        self.compiled_pattern = re.compile(self.pattern)
        self.special_tokens: dict[str, int] = {}
        self.inverse_special_tokens: dict[int, str] = {}

    def load(self, model_file: str) -> None:
        """Load a ``.model`` file and refresh the compiled pattern and special-token maps."""
        super().load(model_file)
        self.compiled_pattern = re.compile(self.pattern)
        self.inverse_special_tokens = {v: k for k, v in self.special_tokens.items()}

    def train(
        self,
        text: str,
        vocab_size: int,
        verbose: bool = False,
        on_merge: Callable[[int, int], None] | None = None,
    ) -> None:
        """Learn up to ``vocab_size - 256`` merges over regex chunks of ``text``.

        ``on_merge(done, total)`` is called after each merge (progress reporting only).
        """
        if vocab_size < 256:
            raise ValueError(f"vocab_size must be >= 256, got {vocab_size}")
        num_merges = vocab_size - 256
        # Identical chunks always merge identically, so count each distinct chunk once,
        # weighted by frequency. Counter keeps first-occurrence order, so max() ties
        # break exactly as in minbpe (tests/test_tokenizer.py checks equivalence).
        chunk_counts = Counter(re.findall(self.compiled_pattern, text))
        ids = [list(ch.encode("utf-8")) for ch in chunk_counts]
        freqs = list(chunk_counts.values())
        merges: dict[tuple[int, int], int] = {}
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for i in range(num_merges):
            stats: dict[tuple[int, int], int] = {}
            for chunk_ids, freq in zip(ids, freqs):
                get_stats(chunk_ids, stats, freq)
            if not stats:
                break
            pair = max(stats, key=stats.get)
            idx = 256 + i
            ids = [merge(chunk_ids, pair, idx) for chunk_ids in ids]
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
            if verbose:
                print(
                    f"merge {i + 1}/{num_merges}: {pair} -> {idx} "
                    f"({vocab[idx]!r}) had {stats[pair]} occurrences"
                )
            if on_merge is not None:
                on_merge(i + 1, num_merges)
        self.merges = merges
        self.vocab = vocab

    def register_special_tokens(self, special_tokens: dict[str, int]) -> None:
        """Register special tokens, e.g. ``{"<|endoftext|>": 100257}``."""
        self.special_tokens = dict(special_tokens)
        self.inverse_special_tokens = {v: k for k, v in special_tokens.items()}

    def decode(self, ids: list[int]) -> str:
        """Decode ids (regular and special) to text; unknown ids raise ValueError."""
        part_bytes: list[bytes] = []
        for idx in ids:
            if idx in self.vocab:
                part_bytes.append(self.vocab[idx])
            elif idx in self.inverse_special_tokens:
                part_bytes.append(self.inverse_special_tokens[idx].encode("utf-8"))
            else:
                raise ValueError(f"invalid token id: {idx}")
        return b"".join(part_bytes).decode("utf-8", errors="replace")

    def _encode_chunk(self, text_bytes: bytes) -> list[int]:
        """Apply merges in rank order to a single chunk's bytes."""
        ids = list(text_bytes)
        while len(ids) >= 2:
            stats = get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode text, treating any special-token strings as ordinary text."""
        ids: list[int] = []
        for chunk in re.findall(self.compiled_pattern, text):
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids

    def encode(self, text: str, allowed_special: str | set[str] = "none_raise") -> list[int]:
        """Encode text, handling special tokens per ``allowed_special``.

        ``"all"``: all registered special tokens; ``"none"``: none;
        ``"none_raise"``: none, and raise ValueError if any appear in ``text``;
        a ``set``: only the listed tokens.
        """
        if allowed_special == "all":
            special = self.special_tokens
        elif allowed_special == "none":
            special = {}
        elif allowed_special == "none_raise":
            special = {}
            found = [token for token in self.special_tokens if token in text]
            if found:
                raise ValueError(
                    f"text contains special token(s) {found}; pass allowed_special='all' "
                    "or a set to encode them as special, or 'none' to encode them as text"
                )
        elif isinstance(allowed_special, set):
            special = {k: v for k, v in self.special_tokens.items() if k in allowed_special}
        else:
            raise ValueError(f"allowed_special={allowed_special} not understood")
        if not special:
            return self.encode_ordinary(text)
        special_pattern = "(" + "|".join(re.escape(k) for k in special) + ")"
        ids: list[int] = []
        for part in re.split(special_pattern, text):
            if part in special:
                ids.append(special[part])
            else:
                ids.extend(self.encode_ordinary(part))
        return ids
