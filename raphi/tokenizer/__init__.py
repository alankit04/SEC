"""Byte-level BPE tokenizers (minbpe-compatible) for RAPHI's from-scratch language model.

``GPT4Tokenizer`` lives in ``raphi.tokenizer.gpt4`` and is not re-exported here, so that
importing this package never pulls in tiktoken.
"""
from .bpe import (
    GPT2_SPLIT_PATTERN,
    GPT4_SPLIT_PATTERN,
    BasicTokenizer,
    RegexTokenizer,
    Tokenizer,
    get_stats,
    merge,
)

__all__ = [
    "Tokenizer",
    "BasicTokenizer",
    "RegexTokenizer",
    "GPT2_SPLIT_PATTERN",
    "GPT4_SPLIT_PATTERN",
    "get_stats",
    "merge",
]
