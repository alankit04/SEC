"""Tests for raphi.tokenizer: minbpe-style BPE with GPT-4 (cl100k_base) parity, and the
SEC 10-K corpus builder / trainer in raphi.tokenizer.corpus (no network: HTTP is mocked)."""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
from pathlib import Path

import httpx
import pytest
import regex
import tiktoken

from raphi.tokenizer import (
    GPT2_SPLIT_PATTERN,
    GPT4_SPLIT_PATTERN,
    BasicTokenizer,
    RegexTokenizer,
    get_stats,
    merge,
)
from raphi.tokenizer import corpus as corpus_mod
from raphi.tokenizer.corpus import (
    EdgarClient,
    FetchError,
    Filing,
    PrimaryDocNotFound,
    SecBlocked,
    html_to_text,
    index_url,
    parse_primary_document_url,
    select_filings,
)
from raphi.tokenizer.gpt4 import GPT4Tokenizer

TRAIN_TEXT = (
    "Item 1A. Risk Factors. Our revenue grew 12% to $1,234.5 million in fiscal 2024, "
    "compared with $1,101.2 million in 2023. We don't expect margins to improve; "
    "they'll remain under pressure. Item 7. Management's Discussion and Analysis.\n\n"
    "Net income (loss) was $(45.6) million. Shares outstanding: 123456789.\n"
    "\tCash and equivalents\t$ 987\t$ 654\r\n"
    "안녕하세요 세계! 😉 Café naïve résumé. 1234567890 abc123def 42nd 3.14159\n"
) * 3

TEST_STRINGS = [
    "",
    "hello world",
    "안녕하세요, 반갑습니다.",
    "emoji 😉🚀 and 👩‍👩‍👧‍👦 family",
    "  mixed \t whitespace\n\n\tand\r\nnewlines   \n",
    "| Revenue | $1,234.5 | 12.5% |\n| Expenses | $(987.0) | (3.2%) |",
    (
        "The Company's ability to comply with covenants under its credit facility, "
        "including a maximum leverage ratio of 3.50x as defined in Section 7.11, "
        "depends on factors beyond its control, as described in Item 1A of this Annual "
        "Report on Form 10-K for the fiscal year ended December 31, 2024."
    ),
]

STEP3_TEXT = "hello world!!!? (안녕하세요!) lol123 😉"
STEP3_IDS = [15339, 1917, 12340, 30, 320, 31495, 230, 75265, 243, 92245, 16715, 28509, 4513, 57037]

PARITY_STRINGS = [
    STEP3_TEXT,
    (
        "UNITED STATES\nSECURITIES AND EXCHANGE COMMISSION\nWashington, D.C. 20549\n\n"
        "FORM 10-K\n\nItem 1. Business\n\nWe design, manufacture and market smartphones.\n\n"
        "Item 1A. Risk Factors\n\nThe Company's business is subject to substantial risks.\n\n"
        "Item 7. Management's Discussion and Analysis of Financial Condition"
    ),
    "Net sales    $ 394,328    $ 365,817\nOperating income (loss)    (1,234.5)    (987.0)\nEPS  6.11  5.61",
    "I'll don't WE'RE they've she'd YOU'LL it's I'M",
    "   leading and trailing spaces   ",
    "line one\r\nline two\r\n\r\nline four\r\n",
    "1234567890 12345678901234567890 0.000123 1e10",
    "See https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000320193&type=10-K",
    "def f(x):\n    return {'a': [1, 2, 3], \"b\": x ** 2}  # comment\n\tif x != 0: pass\n",
    "Café naïve résumé Ångström façade Zürich",
    "中文测试，日本語のテキスト、한국어 텍스트。",
    "family 👩‍👩‍👧‍👦 flag 🏳️‍🌈 thumbs 👍🏽 heart ❤️",
    "Multiple   spaces\t\ttabs\n\n\n  \n newline-heavy \n",
    "Total: $(12,345,678) (unaudited) — 45.6%; Q4'24 vs. Q4'23 +3.1pp",
]


def _trained(cls):
    tok = cls()
    tok.train(TRAIN_TEXT, 256 + 64)
    return tok


@pytest.fixture(scope="module")
def gpt4() -> GPT4Tokenizer:
    return GPT4Tokenizer()


@pytest.fixture(scope="module")
def cl100k():
    return tiktoken.get_encoding("cl100k_base")


# 1. primitives
def test_get_stats_and_merge():
    assert get_stats([1, 2, 3, 1, 2]) == {(1, 2): 2, (2, 3): 1, (3, 1): 1}
    counts = {(1, 2): 5}
    get_stats([1, 2], counts)
    assert counts == {(1, 2): 6}
    assert get_stats([7]) == {}
    assert merge([5, 6, 6, 7, 9, 1], (6, 7), 99) == [5, 6, 99, 9, 1]
    assert merge([1, 1, 1], (1, 1), 2) == [2, 1]
    assert merge([1, 1, 1, 1], (1, 1), 2) == [2, 2]


# 2. Wikipedia BPE example
def test_wikipedia_example():
    tok = BasicTokenizer()
    text = "aaabdaaabac"
    tok.train(text, 256 + 3)
    ids = tok.encode(text)
    assert ids == [258, 100, 258, 97, 99]
    assert tok.decode(ids) == text


def test_basic_train_stops_early_without_pairs():
    tok = BasicTokenizer()
    tok.train("ab", 256 + 10)
    assert tok.merges == {(97, 98): 256}


# 3. round trips
@pytest.mark.parametrize("cls", [BasicTokenizer, RegexTokenizer])
@pytest.mark.parametrize("text", TEST_STRINGS)
def test_round_trip(cls, text):
    tok = _trained(cls)
    assert tok.decode(tok.encode(text)) == text


# 4. determinism
@pytest.mark.parametrize("cls", [BasicTokenizer, RegexTokenizer])
def test_training_is_deterministic(cls):
    assert _trained(cls).merges == _trained(cls).merges


# 5. regex chunk boundaries
def test_regex_tokens_never_mix_letters_and_digits():
    tok = RegexTokenizer()
    tok.train(TRAIN_TEXT, 256 + 200)
    for idx in tok.merges.values():
        s = tok.vocab[idx].decode("utf-8", errors="ignore")
        has_letter = any(ch.isalpha() for ch in s)
        has_digit = any(ch.isdigit() for ch in s)
        assert not (has_letter and has_digit), repr(s)
        digit_run = regex.findall(r"\p{N}+", s)
        assert all(len(run) <= 3 for run in digit_run), repr(s)


# 6. save / load
@pytest.mark.parametrize("cls", [BasicTokenizer, RegexTokenizer])
def test_save_load(cls, tmp_path):
    tok = _trained(cls)
    if isinstance(tok, RegexTokenizer):
        tok.register_special_tokens({"<|endoftext|>": 100257, "<|fim_prefix|>": 100258})
    prefix = os.path.join(tmp_path, "tok")
    tok.save(prefix)
    assert os.path.exists(prefix + ".model")
    assert os.path.exists(prefix + ".vocab")

    fresh = cls()
    fresh.load(prefix + ".model")
    assert fresh.merges == tok.merges
    assert fresh.pattern == tok.pattern
    assert fresh.special_tokens == tok.special_tokens
    for text in TEST_STRINGS:
        assert fresh.encode(text) == tok.encode(text)
    if isinstance(tok, RegexTokenizer):
        text = "<|endoftext|>hello<|fim_prefix|> world"
        assert fresh.encode(text, allowed_special="all") == tok.encode(text, allowed_special="all")
        assert fresh.decode(fresh.encode(text, allowed_special="all")) == text


def test_load_rejects_wrong_extension(tmp_path):
    with pytest.raises(ValueError):
        BasicTokenizer().load(os.path.join(tmp_path, "tok.txt"))


# 7. special tokens
def test_special_tokens_modes():
    tok = _trained(RegexTokenizer)
    tok.register_special_tokens({"<|endoftext|>": 100257, "<|fim_prefix|>": 100258})
    text = "<|endoftext|>hi<|fim_prefix|>"

    with pytest.raises(ValueError, match="special token"):
        tok.encode(text)
    with pytest.raises(ValueError, match="special token"):
        tok.encode(text, allowed_special="none_raise")

    ids_all = tok.encode(text, allowed_special="all")
    assert ids_all[0] == 100257 and ids_all[-1] == 100258
    assert tok.decode(ids_all) == text

    ids_none = tok.encode(text, allowed_special="none")
    assert 100257 not in ids_none and 100258 not in ids_none
    assert ids_none == tok.encode_ordinary(text)
    assert tok.decode(ids_none) == text

    ids_set = tok.encode(text, allowed_special={"<|endoftext|>"})
    assert ids_set[0] == 100257
    assert 100258 not in ids_set
    assert tok.decode(ids_set) == text

    with pytest.raises(ValueError):
        tok.encode(text, allowed_special="bogus")
    with pytest.raises(ValueError, match="invalid token id"):
        tok.decode([999999])


# 8. GPT-4 parity
def test_gpt4_step3_literal_ids(gpt4, cl100k):
    assert gpt4.encode(STEP3_TEXT) == STEP3_IDS
    assert cl100k.encode(STEP3_TEXT) == STEP3_IDS
    assert gpt4.decode(STEP3_IDS) == STEP3_TEXT


def test_gpt4_step4_special_tokens(gpt4, cl100k):
    text = "<|endoftext|>hello world"
    ids = gpt4.encode(text, allowed_special="all")
    assert ids == cl100k.encode(text, allowed_special="all")
    assert ids[0] == 100257
    assert gpt4.decode(ids) == cl100k.decode(ids) == text


@pytest.mark.parametrize("text", PARITY_STRINGS)
def test_gpt4_parity(gpt4, cl100k, text):
    ids = gpt4.encode(text)
    assert ids == cl100k.encode(text)
    assert gpt4.decode(ids) == cl100k.decode(ids) == text


def _random_strings(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    pools = [
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "0123456789",
        " \t\n\r  ",
        "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~",
        "éüñ안녕中文😉👍🏽€—",
    ]
    weights = [40, 15, 20, 15, 10]
    out = []
    for _ in range(n):
        length = rng.randint(0, 80)
        out.append(
            "".join(rng.choice(rng.choices(pools, weights)[0]) for _ in range(length))
        )
    return out


def test_gpt4_parity_random(gpt4, cl100k):
    strings = _random_strings(200, seed=1337)
    mismatches = [s for s in strings if gpt4.encode(s) != cl100k.encode(s)]
    assert not mismatches, mismatches[:5]
    for s in strings:
        assert gpt4.decode(gpt4.encode(s)) == s


def test_gpt4_not_trainable(gpt4, tmp_path):
    with pytest.raises(NotImplementedError):
        gpt4.train("x", 300)
    with pytest.raises(NotImplementedError):
        gpt4.save(os.path.join(tmp_path, "g"))
    with pytest.raises(NotImplementedError):
        gpt4.load(os.path.join(tmp_path, "g.model"))
    path = os.path.join(tmp_path, "gpt4.vocab")
    gpt4.save_vocab(path)
    assert os.path.getsize(path) > 0


# 9. split patterns vs tiktoken
# tiktoken 0.14 ships a textually different (possessive-quantifier, `\s++$`) variant of
# both patterns, so `_pat_str ==` the minbpe literal cannot hold. The literal minbpe
# constants are asserted, and their chunking is compared with tiktoken's own pattern.
def test_pattern_constants_are_minbpe_literals():
    assert GPT2_SPLIT_PATTERN == (
        r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    )
    assert GPT4_SPLIT_PATTERN == (
        r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
    )


def _split_corpus() -> list[str]:
    return TEST_STRINGS + PARITY_STRINGS + [TRAIN_TEXT] + _random_strings(500, seed=7)


def test_gpt4_pattern_matches_tiktoken_cl100k():
    # tiktoken's cl100k pattern adds a `\s++$` branch, so chunking can differ only in
    # whitespace at the very end of the string (e.g. "!0\n " -> "\n"," " vs "\n ").
    # Away from end-of-string whitespace the chunking must be identical.
    tk_pat = regex.compile(tiktoken.get_encoding("cl100k_base")._pat_str)
    ours = regex.compile(GPT4_SPLIT_PATTERN)
    for s in _split_corpus():
        if ours.findall(s) != tk_pat.findall(s):
            assert s[-1:].isspace(), repr(s)
            assert ours.findall(s.rstrip()) == tk_pat.findall(s.rstrip()), repr(s)


def test_gpt4_parity_trailing_whitespace_exhaustive(gpt4, cl100k):
    # The end-of-string chunking difference above must never change token ids.
    for prefix in ["a", "x;", "  ", "1", "Item 7."]:
        for n in range(1, 5):
            for tail in itertools.product(["\n", " ", "\t", "\r"], repeat=n):
                s = prefix + "".join(tail)
                assert gpt4.encode(s) == cl100k.encode(s), repr(s)


def test_gpt2_pattern_matches_tiktoken_gpt2():
    try:
        enc = tiktoken.get_encoding("gpt2")
    except Exception as exc:  # network download unavailable
        pytest.skip(f"tiktoken gpt2 encoding unavailable offline: {exc}")
    tk_pat = regex.compile(enc._pat_str)
    ours = regex.compile(GPT2_SPLIT_PATTERN)
    for s in _split_corpus():
        assert ours.findall(s) == tk_pat.findall(s), repr(s)


# Input validation must survive `python -O` (asserts are stripped there).
def test_validation_survives_python_O():
    import subprocess
    import sys

    code = (
        "from raphi.tokenizer import RegexTokenizer\n"
        "t = RegexTokenizer(); t.train('hello world ' * 20, 260)\n"
        "t.register_special_tokens({'<|endoftext|>': 1000})\n"
        "try:\n    t.encode('a<|endoftext|>b')\nexcept ValueError:\n    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert subprocess.run([sys.executable, "-O", "-c", code], cwd=root).returncode == 0


def _naive_minbpe_regex_merges(text, vocab_size, pattern):
    """Reference: Karpathy's minbpe RegexTokenizer.train, one list per chunk occurrence."""
    chunks = [list(c.encode("utf-8")) for c in regex.findall(pattern, text)]
    merges = {}
    for i in range(vocab_size - 256):
        stats = {}
        for c in chunks:
            get_stats(c, stats)
        if not stats:
            break
        pair = max(stats, key=stats.get)
        chunks = [merge(c, pair, 256 + i) for c in chunks]
        merges[pair] = 256 + i
    return merges


@pytest.mark.parametrize("pattern", [GPT2_SPLIT_PATTERN, GPT4_SPLIT_PATTERN])
def test_regex_train_matches_naive_minbpe(pattern):
    text = TRAIN_TEXT + "\n".join(TEST_STRINGS + PARITY_STRINGS)
    tok = RegexTokenizer(pattern=pattern)
    tok.train(text, 256 + 200)
    assert list(tok.merges.items()) == list(_naive_minbpe_regex_merges(text, 256 + 200, pattern).items())


# ======================================================== corpus ========
GOOD_UA = "Test User test.user@university.edu"


# ---------------------------------------------------------------- select ----
def _write_sub(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["\t".join(columns)]
    for row in rows:
        lines.append("\t".join(row.get(c, "") for c in columns))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _row(adsh, cik, name, form, filed, afs):
    return {"adsh": adsh, "cik": cik, "name": name, "form": form, "filed": filed,
            "afs": afs, "sic": "1000", "period": "20241231", "fy": "2024", "fp": "FY"}


def test_select_filters_dedupes_and_orders(tmp_path):
    cols_a = ["adsh", "cik", "name", "sic", "afs", "form", "period", "fy", "fp", "filed"]
    # Same columns, reordered: must still be found by name.
    cols_b = ["filed", "fp", "form", "name", "fy", "adsh", "period", "afs", "sic", "cik"]
    _write_sub(tmp_path / "2025q1" / "sub.txt", cols_a, [
        _row("A-1", "100", "Alpha old", "10-K", "20250115", "1-LAF"),
        _row("B-1", "200", "Beta", "10-K", "20250210", "2-ACC"),
        _row("C-1", "300", "Gamma", "10-Q", "20250301", "1-LAF"),
        _row("D-1", "400", "Delta amend", "10-K/A", "20250320", "1-LAF"),
        _row("E-1", "500", "Eps", "10-K", "20250301", "1-LAF"),
        _row("F-1", "600", "Phi", "10-K", "20250301", "4-NON"),
    ])
    _write_sub(tmp_path / "2025q4" / "sub.txt", cols_b, [
        _row("A-2", "100", "Alpha new", "10-K", "20251201", "1-LAF"),
        _row("A-3", "100", "Alpha amend", "10-K/A", "20251215", "1-LAF"),
        _row("G-1", "50", "Omega", "10-K", "20250301", "1-LAF"),
        _row("H-1", "700", "Eta", "10-K", "20251101", "5-SRA"),
    ])
    got = select_filings(tmp_path, 100)
    assert [f.adsh for f in got] == ["A-2", "G-1", "E-1", "B-1", "H-1", "F-1"]
    assert got[0] == Filing(adsh="A-2", cik="100", name="Alpha new", filed="20251201", afs="1-LAF")
    assert all(f.adsh not in {"C-1", "D-1", "A-3", "A-1"} for f in got)
    assert [f.adsh for f in select_filings(tmp_path, 2)] == ["A-2", "G-1"]


# ----------------------------------------------------------------- fetch ----
@pytest.mark.parametrize("value", [
    None, "", "   ", "Test User", "Name name@example.com", "RAPHI bot@raphi.ai",
    "Your Name you@uni.edu", "Bob contact@company.org",
])
def test_from_env_rejects_bad_user_agents(tmp_path, value):
    env = {} if value is None else {"EDGAR_USER_AGENT": value}
    with pytest.raises(RuntimeError):
        EdgarClient.from_env(cache_dir=tmp_path, env=env)


def test_from_env_accepts_well_formed(tmp_path, caplog):
    caplog.set_level("INFO")
    client = EdgarClient.from_env(cache_dir=tmp_path, env={"EDGAR_USER_AGENT": GOOD_UA})
    assert isinstance(client, EdgarClient)
    assert "EDGAR_USER_AGENT is set" in caplog.text
    assert "test.user@university.edu" not in caplog.text


INDEX_HTML = """<html><body>
<table class="tableFile" summary="Document Format Files">
<tr><th scope="col">Seq</th><th scope="col">Description</th><th scope="col">Document</th>
<th scope="col">Type</th><th scope="col">Size</th></tr>
<tr><td>1</td><td>10-K/A</td><td><a href="/Archives/edgar/data/1/000000000125000001/amend.htm">amend.htm</a></td><td>10-K/A</td><td>1</td></tr>
<tr><td>2</td><td>ANNUAL REPORT</td><td><a href="{href}">doc.htm</a></td><td>10-K</td><td>9</td></tr>
<tr><td>3</td><td>EX-21</td><td><a href="/Archives/edgar/data/1/000000000125000001/ex21.htm">ex21.htm</a></td><td>EX-21</td><td>1</td></tr>
</table></body></html>"""


def test_index_parsing_plain_link():
    html = INDEX_HTML.format(href="/Archives/edgar/data/1/000000000125000001/doc.htm")
    assert parse_primary_document_url(html) == \
        "https://www.sec.gov/Archives/edgar/data/1/000000000125000001/doc.htm"


def test_index_parsing_ix_link():
    html = INDEX_HTML.format(href="/ix?doc=/Archives/edgar/data/1/000000000125000001/doc.htm")
    assert parse_primary_document_url(html) == \
        "https://www.sec.gov/Archives/edgar/data/1/000000000125000001/doc.htm"


def test_index_parsing_not_found():
    html = INDEX_HTML.replace("<td>10-K</td>", "<td>10-K405</td>").format(href="/x.htm")
    with pytest.raises(PrimaryDocNotFound):
        parse_primary_document_url(html)


class FakeHTTP:
    """Stand-in for httpx.Client: returns queued (status, body) per URL."""

    def __init__(self, responses: dict):
        self.responses = {k: list(v) for k, v in responses.items()}
        self.calls: list[str] = []

    def get(self, url, headers=None, timeout=None):
        self.calls.append(url)
        assert headers and headers["User-Agent"] == GOOD_UA
        queue = self.responses[url]
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        status, body = item
        return httpx.Response(status, content=body, request=httpx.Request("GET", url))


def _client(tmp_path, http, **kw):
    return EdgarClient(GOOD_UA, cache_dir=tmp_path / "cache", http=http,
                       sleep=lambda s: None, **kw)


def test_cache_prevents_second_http_call(tmp_path):
    url = "https://www.sec.gov/a.htm"
    http = FakeHTTP({url: [(200, b"hello")]})
    client = _client(tmp_path, http)
    assert client.get_bytes(url) == b"hello"
    assert client.get_bytes(url) == b"hello"
    assert len(http.calls) == 1
    fresh = _client(tmp_path, http)  # new client, same cache dir
    assert fresh.get_bytes(url) == b"hello"
    assert len(http.calls) == 1
    expected = tmp_path / "cache" / hashlib.sha256(url.encode()).hexdigest()
    assert expected.read_bytes() == b"hello"


def test_403_raises_sec_blocked(tmp_path):
    url = "https://www.sec.gov/b.htm"
    http = FakeHTTP({url: [(403, b"blocked")]})
    with pytest.raises(SecBlocked):
        _client(tmp_path, http).get_bytes(url)
    assert len(http.calls) == 1


def test_decoding_error_retries_then_fetch_error(tmp_path):
    url = "https://www.sec.gov/e.htm"
    http = FakeHTTP({url: [httpx.DecodingError("bad gzip")]})
    with pytest.raises(FetchError):
        _client(tmp_path, http).get_bytes(url)
    assert len(http.calls) == 4


def test_503_retries_then_succeeds(tmp_path):
    url = "https://www.sec.gov/c.htm"
    http = FakeHTTP({url: [(503, b""), httpx.ConnectError("boom"), (429, b""), (200, b"ok")]})
    assert _client(tmp_path, http).get_bytes(url) == b"ok"
    assert len(http.calls) == 4


def test_repeated_5xx_raises_fetch_error(tmp_path):
    url = "https://www.sec.gov/d.htm"
    http = FakeHTTP({url: [(500, b"")]})
    with pytest.raises(FetchError):
        _client(tmp_path, http).get_bytes(url)
    assert len(http.calls) == 4  # 1 attempt + 3 retries


def test_rate_limit_spacing(tmp_path):
    now = [0.0]
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        now[0] += s

    http = FakeHTTP({f"https://www.sec.gov/{i}": [(200, b"x")] for i in range(3)})
    client = EdgarClient(GOOD_UA, 8.0, cache_dir=tmp_path / "c", http=http,
                         sleep=sleep, clock=lambda: now[0])
    for i in range(3):
        client.get_bytes(f"https://www.sec.gov/{i}")
    assert sleeps == [pytest.approx(0.125), pytest.approx(0.125)]
    with pytest.raises(ValueError):
        EdgarClient(GOOD_UA, 10.0, cache_dir=tmp_path / "c")


# ----------------------------------------------------------------- clean ----
CLEAN_FIXTURE = """<html><head><title>Ignored title</title><style>p {color:red}</style></head>
<body>
<div style="display: none"><ix:header><ix:hidden>HIDDEN FACT</ix:hidden></ix:header></div>
<ix:header>also hidden</ix:header>
<script>var x = "<p>no</p>";</script>
<div><div>Item 1.   Business</div>
<p>Smith &amp; Co.&#160;sells&nbsp;widgets
  across   regions.</p></div>
<table>
<tr><td>Revenue</td><td> $ </td><td>1,234</td></tr>
<tr><th>Net&nbsp;income</th><td></td><td>56</td></tr>
</table>
<p>Café — Unicode kept<br>next line</p>
<div><div><div></div></div></div><div><div><div></div></div></div>
<p>End</p>
</body></html>"""

CLEAN_EXPECTED = (
    "Item 1. Business\n"
    "\n"
    "Smith & Co. sells widgets across regions.\n"
    "\n"
    "\n"
    "Revenue\t$\t1,234\n"
    "\n"
    "Net income\t56\n"
    "\n"
    "\n"
    "Café — Unicode kept\n"
    "next line\n"
    "\n"
    "\n"
    "End"
)


def test_html_to_text_exact():
    assert html_to_text(CLEAN_FIXTURE) == CLEAN_EXPECTED


def test_html_to_text_bare_ampersand_not_rewritten():
    # Sloppy HTML often has unescaped '&'; it must not gain a ';' (R&D -> R&D;).
    assert html_to_text("<p>R&D and AT&T &amp; Co&#160;Ltd</p>") == "R&D and AT&T & Co Ltd"


def test_heldout_is_independent_of_document_text(tmp_path):
    # Changing the cleaner must not move documents between train and held-out.
    assert corpus_mod.is_heldout("0000320193-24-000123") == corpus_mod.is_heldout("0000320193-24-000123")
    out = tmp_path / "c"
    (out / "docs").mkdir(parents=True)
    adshs = [f"0000000000-25-{i:06d}" for i in range(50)]
    def write(suffix):
        with (out / "manifest.jsonl").open("w") as fh:
            for a in adshs:
                t = f"doc {a} {suffix}"
                (out / "docs" / f"{a}.txt").write_text(t)
                fh.write(json.dumps({"adsh": a, "sha256_text": hashlib.sha256(t.encode()).hexdigest(),
                                     "html_bytes": 1, "text_bytes": len(t)}) + "\n")
        corpus_mod.write_splits(out, sample_bytes=10**9)
        return [line.split()[1] for line in (out / "heldout.txt").read_text().splitlines()
                if line.startswith("doc ")]
    assert write("v1") == write("v2-cleaner-changed")


# --------------------------------------------------------- corpus build ----
class FakeClient:
    def __init__(self, docs: dict):
        self.docs = docs  # adsh -> html (None = no primary doc)
        self.calls: list[str] = []

    def primary_document_url(self, filing):
        self.calls.append(filing.adsh)
        if self.docs.get(filing.adsh) is None:
            raise PrimaryDocNotFound("none")
        return f"https://www.sec.gov/Archives/{filing.adsh}.htm"

    def get_bytes(self, url):
        adsh = url.rsplit("/", 1)[1][:-4]
        return self.docs[adsh].encode("utf-8")


def _filings(k):
    return [Filing(adsh=f"0000000000-25-00000{i}", cik=str(i + 1), name=f"Co {i}",
                   filed="20250101", afs="1-LAF") for i in range(k)]


def test_build_end_to_end(tmp_path):
    out = tmp_path / "corpus"
    filings = _filings(4)
    docs = {f.adsh: f"<html><body><p>Annual report of {f.name}.</p><p>{'word ' * (i + 1)}</p></body></html>"
            for i, f in enumerate(filings[:3])}
    docs[filings[3].adsh] = None  # PrimaryDocNotFound -> failure logged
    client = FakeClient(docs)

    entries = corpus_mod.fetch_documents(filings[:2], out, client, n=4)
    assert len(entries) == 2
    entries = corpus_mod.fetch_documents(filings, out, client, n=4)  # resume
    assert client.calls == [f.adsh for f in filings[:2]] + [filings[2].adsh, filings[3].adsh]

    manifest = [json.loads(line) for line in (out / "manifest.jsonl").read_text().splitlines()]
    assert [m["adsh"] for m in manifest] == [f.adsh for f in filings[:3]]
    for m, f in zip(manifest, filings):
        text = (out / "docs" / f"{f.adsh}.txt").read_bytes()
        assert m["cik"] == f.cik and m["name"] == f.name and m["filed"] == f.filed
        assert m["url"] == f"https://www.sec.gov/Archives/{f.adsh}.htm"
        assert m["html_bytes"] == len(docs[f.adsh].encode())
        assert m["text_bytes"] == len(text)
        assert m["sha256_text"] == hashlib.sha256(text).hexdigest()
        assert text.decode().startswith(f"Annual report of {f.name}.")
    failures = [json.loads(line) for line in (out / "failures.jsonl").read_text().splitlines()]
    assert [x["adsh"] for x in failures] == [filings[3].adsh]
    assert failures[0]["error_type"] == "PrimaryDocNotFound"

    result = corpus_mod.write_splits(out, sample_bytes=10**9)
    texts = {m["adsh"]: (out / "docs" / f"{m['adsh']}.txt").read_text() for m in manifest}
    def adsh_hash(a):
        return int(hashlib.sha256(a.encode()).hexdigest()[:8], 16)

    order = sorted(texts, key=lambda a: (adsh_hash(a), a))
    expected_train = [texts[a] for a in order if adsh_hash(a) % 10]
    expected_held = [texts[a] for a in order if not adsh_hash(a) % 10]
    train = (out / "train.txt").read_text()
    held = (out / "heldout.txt").read_text()
    sep = "\n<|endoftext|>\n"
    assert train == (sep.join(expected_train) + "\n" if expected_train else "")
    assert held == (sep.join(expected_held) + "\n" if expected_held else "")
    assert result["train_docs"] + result["heldout_docs"] == 3

    # Deterministic: re-running the split gives identical bytes.
    before = {n: (out / n).read_bytes() for n in ("train.txt", "heldout.txt")}
    corpus_mod.write_splits(out, sample_bytes=10**9)
    assert before == {n: (out / n).read_bytes() for n in ("train.txt", "heldout.txt")}


def test_split_separator_and_sample_cap(tmp_path, monkeypatch):
    out = tmp_path / "c"
    (out / "docs").mkdir(parents=True)
    monkeypatch.setattr(corpus_mod, "is_heldout", lambda adsh: False)  # all train
    texts = {f"a{i}": f"document {i} " + "x" * 100 for i in range(5)}
    with (out / "manifest.jsonl").open("w") as fh:
        for adsh, t in texts.items():
            (out / "docs" / f"{adsh}.txt").write_text(t)
            fh.write(json.dumps({"adsh": adsh, "sha256_text": hashlib.sha256(t.encode()).hexdigest(),
                                 "html_bytes": 1, "text_bytes": len(t)}) + "\n")
    doc_len = len(texts["a0"])
    sep = "\n<|endoftext|>\n"
    cap = 2 * doc_len + len(sep) + 1 + len(sep) + 50  # fits 2 whole docs, not 3
    result = corpus_mod.write_splits(out, sample_bytes=cap)
    sample = (out / "train_sample_20mb.txt").read_text()
    assert result["sample_docs"] == 2
    first, second = sorted(texts, key=lambda a: (corpus_mod._adsh_hash(a), a))[:2]
    assert sample == texts[first] + sep + texts[second] + "\n"
    assert len(sample.encode()) <= cap
    train = (out / "train.txt").read_text()
    assert train.count("<|endoftext|>") == 4
    assert "\n<|endoftext|>\n" in train


def test_build_403_aborts(tmp_path):
    class Blocked(FakeClient):
        def primary_document_url(self, filing):
            raise SecBlocked("403")

    with pytest.raises(SecBlocked):
        corpus_mod.fetch_documents(_filings(2), tmp_path / "o", Blocked({}), n=2)
    assert not (tmp_path / "o" / "manifest.jsonl").exists()


def test_cli_dry_run_no_network(tmp_path, capsys):
    cols = ["adsh", "cik", "name", "afs", "form", "filed"]
    _write_sub(tmp_path / "data" / "2025q1" / "sub.txt", cols,
               [_row("X-1", "1", "Xco", "10-K", "20250101", "1-LAF")])
    rc = corpus_mod.main(["fetch", "--n", "5", "--out", str(tmp_path / "o"), "--dry-run",
                         "--data-dir", str(tmp_path / "data")])
    assert rc == 0
    assert "X-1\t1\tXco\t20250101" in capsys.readouterr().out
    assert not (tmp_path / "o").exists()


def test_index_url_format():
    f = Filing(adsh="0000320193-25-000079", cik="0000320193", name="A", filed="1", afs="1-LAF")
    assert index_url(f) == ("https://www.sec.gov/Archives/edgar/data/320193/"
                            "000032019325000079/0000320193-25-000079-index.htm")


# ------------------------------------------------------- review follow-ups ----
@pytest.mark.parametrize("cls", [BasicTokenizer, RegexTokenizer])
def test_train_rejects_small_vocab(cls):
    with pytest.raises(ValueError, match="vocab_size"):
        cls().train("hello", 255)


def test_load_rejects_wrong_version(tmp_path):
    path = tmp_path / "tok.model"
    path.write_text("minbpe v2\n\n0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="minbpe v1"):
        RegexTokenizer().load(str(path))


def test_429_honours_numeric_retry_after(tmp_path):
    url = "https://www.sec.gov/r.htm"
    sleeps = []
    responses = [
        httpx.Response(429, headers={"Retry-After": "7"}, request=httpx.Request("GET", url)),
        httpx.Response(429, headers={"Retry-After": "3600"}, request=httpx.Request("GET", url)),
        httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"},
                       request=httpx.Request("GET", url)),
        httpx.Response(200, content=b"ok", request=httpx.Request("GET", url)),
    ]

    class SeqHTTP:
        def get(self, url, headers=None, timeout=None):
            return responses.pop(0)

    now = [0.0]

    def sleep(s):
        sleeps.append(s)
        now[0] += s

    client = EdgarClient(GOOD_UA, cache_dir=tmp_path / "cache", http=SeqHTTP(),
                         sleep=sleep, clock=lambda: now[0], backoff_base=1.0)
    assert client.get_bytes(url) == b"ok"
    # 7s as given, 3600s capped at 60s, non-numeric date falls back to backoff (2**2).
    assert sleeps == [7.0, 60.0, 4.0]


# ------------------------------------------------------------- train cmd ----
_SEP = "\n<|endoftext|>\n"
_TRAIN_DOCS = [
    "Item 1A. Risk Factors. Our revenue grew 12% to $1,234.5 million in fiscal 2024.",
    "Management's Discussion and Analysis of Financial Condition and Results of Operations.",
    "Net income (loss) was $(45.6) million; liquidity and capital resources remain adequate.",
    "The Company's credit facility contains covenants, including a maximum leverage ratio.",
] * 3
_HELDOUT_DOCS = [
    "Item 7A. Quantitative and Qualitative Disclosures About Market Risk.",
    "Café résumé 😉 — total: $(12,345,678) (unaudited) 45.6%\n\twith\ttabs",
]


def _fake_corpus(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "train_sample_20mb.txt").write_text(_SEP.join(_TRAIN_DOCS) + "\n", encoding="utf-8")
    (path / "heldout.txt").write_text(_SEP.join(_HELDOUT_DOCS) + "\n", encoding="utf-8")
    return path


def test_split_documents_strips_separator():
    assert corpus_mod.split_documents(_SEP.join(["a", "b\nc"]) + "\n") == ["a", "b\nc"]
    assert corpus_mod.split_documents("") == []
    with pytest.raises(ValueError, match="separator"):
        corpus_mod.split_documents("a <|endoftext|> b\n")


def test_train_command_writes_model_and_eval(tmp_path, capsys):
    corpus = _fake_corpus(tmp_path / "corpus")
    vocab_size = 256 + 120
    out = tmp_path / "model" / "raphi"
    rc = corpus_mod.main(["train", "--corpus", str(corpus), "--vocab-size", str(vocab_size),
                          "--out", str(out)])
    assert rc == 0
    printed = capsys.readouterr().out
    assert "merge 120/120" in printed
    for ext in (".model", ".vocab", ".eval.json"):
        assert Path(f"{out}{ext}").exists()

    tok = RegexTokenizer()
    tok.load(f"{out}.model")
    assert tok.pattern == GPT4_SPLIT_PATTERN
    assert len(tok.merges) == vocab_size - 256
    assert tok.special_tokens == {"<|endoftext|>": vocab_size}
    learned = [b for idx, b in tok.vocab.items() if idx not in tok.inverse_special_tokens]
    assert not any(b"<|" in b or b"|>" in b for b in learned)
    assert tok.encode("<|endoftext|>", allowed_special="all") == [vocab_size]

    result = json.loads(Path(f"{out}.eval.json").read_text())
    assert result["roundtrip_failures"] == 0
    assert result["heldout_docs"] == len(_HELDOUT_DOCS)
    assert result["heldout_bytes"] == sum(len(d.encode()) for d in _HELDOUT_DOCS)
    assert result["raphi_tokens"] == sum(len(tok.encode(d)) for d in _HELDOUT_DOCS)
    assert result["raphi_bytes_per_token"] == pytest.approx(result["heldout_bytes"] / result["raphi_tokens"])
    enc = tiktoken.get_encoding("cl100k_base")
    assert result["cl100k_tokens"] == sum(len(enc.encode_ordinary(d)) for d in _HELDOUT_DOCS)


def test_train_without_tiktoken_skips_cl100k(tmp_path, capsys, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "tiktoken":
            raise ImportError("no tiktoken")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    corpus = _fake_corpus(tmp_path / "corpus")
    result = corpus_mod.train_tokenizer(corpus, 256 + 20, str(tmp_path / "raphi"))
    assert result["cl100k_tokens"] is None
    assert "cl100k comparison skipped: tiktoken not installed" in capsys.readouterr().out


def test_train_is_deterministic(tmp_path):
    corpus = _fake_corpus(tmp_path / "corpus")
    corpus_mod.train_tokenizer(corpus, 256 + 80, str(tmp_path / "a"))
    corpus_mod.train_tokenizer(corpus, 256 + 80, str(tmp_path / "b"))
    assert (tmp_path / "a.model").read_bytes() == (tmp_path / "b.model").read_bytes()


def test_document_text_strips_nested_separator():
    raw = b"<html><body><p>a &lt;|endo&lt;|endoftext|&gt;ftext|&gt; b</p></body></html>"
    text = corpus_mod.document_text("https://www.sec.gov/x.htm", raw)
    assert "<|endoftext|>" not in text
    assert text == "a  b"  # separator removed after whitespace normalisation
    assert corpus_mod.strip_separator("<|endo<|endoftext|>ftext|>x") == "x"


def test_write_splits_rejects_doc_containing_separator(tmp_path):
    out = tmp_path / "c"
    (out / "docs").mkdir(parents=True)
    adsh = "0000000000-25-000001"
    t = "bad <|endoftext|> doc"
    (out / "docs" / f"{adsh}.txt").write_text(t)
    (out / "manifest.jsonl").write_text(json.dumps({"adsh": adsh, "sha256_text": "x",
                                                    "html_bytes": 1, "text_bytes": len(t)}) + "\n")
    with pytest.raises(ValueError, match=f"docs/{adsh}.txt"):
        corpus_mod.write_splits(out, sample_bytes=10**9)


def test_train_exits_3_on_roundtrip_failures(tmp_path, monkeypatch, capsys):
    corpus = _fake_corpus(tmp_path / "corpus")
    out = tmp_path / "raphi"
    monkeypatch.setattr(RegexTokenizer, "decode", lambda self, ids: "corrupted")
    rc = corpus_mod.main(["train", "--corpus", str(corpus), "--vocab-size", "276", "--out", str(out)])
    assert rc == 3
    assert "round-trip failures: 2" in capsys.readouterr().err
    assert json.loads(Path(f"{out}.eval.json").read_text())["roundtrip_failures"] == 2
