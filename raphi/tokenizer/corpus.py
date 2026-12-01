"""SEC 10-K plain-text corpus builder and RAPHI tokenizer trainer.

    python -m raphi.tokenizer.corpus fetch --n 200 --out data/tokenizer_corpus [--dry-run]
    python -m raphi.tokenizer.corpus train --corpus data/tokenizer_corpus \
        --vocab-size 16384 --out data/tokenizer_corpus/raphi [--verbose]

``fetch`` selects 10-K filings from the local sub.txt datasets, downloads them through a
rate-limited, cached EDGAR client, converts HTML to plain text with the standard library,
and writes the manifest plus deterministic train/held-out splits. It requires
EDGAR_USER_AGENT (real name + email) for non-dry runs.

``train`` learns a GPT-4-pattern RegexTokenizer on the 20 MB sample and evaluates it on the
held-out split.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Iterable, Optional

import httpx

from .bpe import GPT4_SPLIT_PATTERN, RegexTokenizer

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- select ----
REQUIRED_COLUMNS = ("adsh", "cik", "name", "afs", "form", "filed")


@dataclass(frozen=True)
class Filing:
    adsh: str
    cik: str
    name: str
    filed: str
    afs: str


def _afs_group(afs: str) -> int:
    if afs.startswith("1-LAF"):
        return 0
    if afs.startswith("2-ACC"):
        return 1
    return 2


def _int_or_zero(value: str) -> int:
    return int(value) if value.isdigit() else 0


def _read_sub_file(path: Path):
    with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
        header = next(reader, None)
        if header is None:
            return
        index = {name.strip(): i for i, name in enumerate(header)}
        missing = [c for c in REQUIRED_COLUMNS if c not in index]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        width = max(index[c] for c in REQUIRED_COLUMNS)
        for row in reader:
            if len(row) <= width:
                continue
            yield {c: row[index[c]].strip() for c in REQUIRED_COLUMNS}


def select_filings(data_dir: Path, n: int) -> list[Filing]:
    """Return the first ``n`` filings: latest exact-``10-K`` per CIK, ordered
    large accelerated, accelerated, then others; within a group by filed
    descending, then CIK ascending."""
    latest: dict[str, Filing] = {}
    for sub in sorted(Path(data_dir).glob("20*q*/sub.txt")):
        for row in _read_sub_file(sub):
            if row["form"] != "10-K":
                continue
            filing = Filing(
                adsh=row["adsh"],
                cik=row["cik"],
                name=row["name"],
                filed=row["filed"],
                afs=row["afs"],
            )
            current = latest.get(filing.cik)
            if current is None or (filing.filed, filing.adsh) > (current.filed, current.adsh):
                latest[filing.cik] = filing
    ordered = sorted(
        latest.values(),
        key=lambda f: (_afs_group(f.afs), -_int_or_zero(f.filed), _int_or_zero(f.cik), f.cik),
    )
    return ordered[: max(n, 0)]


# ----------------------------------------------------------------- fetch ----
SEC_BASE = "https://www.sec.gov"
USER_AGENT_ENV = "EDGAR_USER_AGENT"
PLACEHOLDER_MARKERS = ("example.com", "raphi.ai", "your", "contact@")
MAX_RETRIES = 3
TIMEOUT_S = 30.0
MAX_RETRY_AFTER_S = 60.0


def _parse_retry_after(value: Optional[str]) -> Optional[float]:
    """Seconds from a numeric ``Retry-After`` header, capped at 60; None if absent/non-numeric."""
    if value is None:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    if seconds != seconds or seconds < 0:  # NaN or negative
        return None
    return min(seconds, MAX_RETRY_AFTER_S)


class EdgarError(Exception):
    """Base class for EDGAR fetch errors."""


class SecBlocked(EdgarError):
    """SEC returned 403: the client is blocked. The whole run must stop."""


class FetchError(EdgarError):
    """A URL could not be fetched (non-retryable status or retries exhausted)."""


class PrimaryDocNotFound(EdgarError):
    """The filing index page has no document row of Type exactly ``10-K``."""


def validate_user_agent(value: Optional[str]) -> str:
    if value is None or not value.strip():
        raise RuntimeError(
            f"{USER_AGENT_ENV} is not set. SEC requires a real contact, e.g. "
            f'{USER_AGENT_ENV}="First Last first.last@yourdomain" (no placeholders).'
        )
    ua = value.strip()
    if "@" not in ua:
        raise RuntimeError(f"{USER_AGENT_ENV} must contain a contact email address (no '@' found).")
    lowered = ua.lower()
    for marker in PLACEHOLDER_MARKERS:
        if marker in lowered:
            raise RuntimeError(
                f"{USER_AGENT_ENV} looks like a placeholder (contains {marker!r}); "
                "set it to your real name and email."
            )
    return ua


class _IndexTableParser(HTMLParser):
    """Collect table rows as lists of (cell_text, first_href) tuples."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[tuple[str, Optional[str]]]] = []
        self._row: Optional[list[tuple[str, Optional[str]]]] = None
        self._cell_text: Optional[list[str]] = None
        self._cell_href: Optional[str] = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._close_cell()
            self._close_row()
            self._row = []
        elif tag in ("td", "th"):
            self._close_cell()
            if self._row is None:
                self._row = []
            self._cell_text = []
            self._cell_href = None
        elif tag == "a" and self._cell_text is not None and self._cell_href is None:
            href = dict(attrs).get("href")
            if href:
                self._cell_href = href

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self._close_cell()
        elif tag == "tr":
            self._close_cell()
            self._close_row()
        elif tag == "table":
            self._close_cell()
            self._close_row()

    def handle_data(self, data):
        if self._cell_text is not None:
            self._cell_text.append(data)

    def _close_cell(self):
        if self._cell_text is not None and self._row is not None:
            text = " ".join("".join(self._cell_text).split())
            self._row.append((text, self._cell_href))
        self._cell_text = None
        self._cell_href = None

    def _close_row(self):
        if self._row:
            self.rows.append(self._row)
        self._row = None

    def close(self):
        super().close()
        self._close_cell()
        self._close_row()


def _normalise_doc_href(href: str) -> str:
    href = href.strip()
    marker = "/ix?doc="
    pos = href.find(marker)
    if pos != -1:
        href = href[pos + len(marker):]
    elif href.startswith("ix?doc="):
        href = href[len("ix?doc="):]
    if href.startswith("http://") or href.startswith("https://"):
        return href
    if not href.startswith("/"):
        href = "/" + href
    return SEC_BASE + href


def parse_primary_document_url(index_html: str) -> str:
    """Return the absolute URL of the document whose Type is exactly ``10-K``."""
    parser = _IndexTableParser()
    parser.feed(index_html)
    parser.close()
    type_col = doc_col = None
    for row in parser.rows:
        labels = [text.lower() for text, _ in row]
        if "type" in labels and "document" in labels:
            type_col = labels.index("type")
            doc_col = labels.index("document")
            continue
        if type_col is None or doc_col is None:
            continue
        if len(row) <= max(type_col, doc_col):
            continue
        if row[type_col][0] == "10-K":
            href = row[doc_col][1]
            if href:
                return _normalise_doc_href(href)
    raise PrimaryDocNotFound("no document row with Type exactly '10-K' on the filing index page")


def index_url(filing: Filing) -> str:
    return (
        f"{SEC_BASE}/Archives/edgar/data/{int(filing.cik)}/"
        f"{filing.adsh.replace('-', '')}/{filing.adsh}-index.htm"
    )


def decode_bytes(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


class EdgarClient:
    def __init__(
        self,
        user_agent: str,
        rate_per_sec: float = 8.0,
        *,
        cache_dir: Path,
        http: Optional[httpx.Client] = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        backoff_base: float = 1.0,
    ) -> None:
        if rate_per_sec <= 0 or rate_per_sec > 8.0:
            raise ValueError("rate_per_sec must be in (0, 8]")
        self._user_agent = validate_user_agent(user_agent)
        self.rate_per_sec = rate_per_sec
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._http = http or httpx.Client(timeout=TIMEOUT_S, follow_redirects=True)
        self._sleep = sleep
        self._clock = clock
        self._backoff_base = backoff_base
        self._min_interval = 1.0 / rate_per_sec
        self._last_request: Optional[float] = None
        self.network_requests = 0

    @classmethod
    def from_env(
        cls,
        cache_dir: Path,
        rate_per_sec: float = 8.0,
        env: Optional[dict] = None,
        **kwargs,
    ) -> "EdgarClient":
        source = os.environ if env is None else env
        ua = validate_user_agent(source.get(USER_AGENT_ENV))
        log.info("%s is set", USER_AGENT_ENV)
        return cls(ua, rate_per_sec, cache_dir=cache_dir, **kwargs)

    def _cache_path(self, url: str) -> Path:
        return self.cache_dir / hashlib.sha256(url.encode("utf-8")).hexdigest()

    def _throttle(self) -> None:
        if self._last_request is not None:
            wait = self._min_interval - (self._clock() - self._last_request)
            if wait > 0:
                self._sleep(wait)
        self._last_request = self._clock()

    def get_bytes(self, url: str) -> bytes:
        """GET ``url`` (cached on disk). Raises SecBlocked on 403, FetchError otherwise."""
        path = self._cache_path(url)
        if path.exists():
            return path.read_bytes()
        headers = {"User-Agent": self._user_agent, "Accept-Encoding": "gzip, deflate"}
        last_error = "unknown error"
        retry_after: Optional[float] = None
        for attempt in range(MAX_RETRIES + 1):
            if attempt:
                if retry_after is not None:
                    self._sleep(retry_after)
                else:
                    self._sleep(self._backoff_base * (2 ** (attempt - 1)))
            retry_after = None
            self._throttle()
            self.network_requests += 1
            try:
                resp = self._http.get(url, headers=headers, timeout=TIMEOUT_S)
            except httpx.RequestError as exc:
                last_error = f"connection error: {type(exc).__name__}"
                continue
            status = resp.status_code
            if status == 403:
                raise SecBlocked(
                    f"SEC returned 403 for {url}; the client is blocked. Stopping the run. "
                    "Check EDGAR_USER_AGENT and request rate."
                )
            if status == 429 or status >= 500:
                last_error = f"HTTP {status}"
                if status == 429:
                    retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                continue
            if status != 200:
                raise FetchError(f"HTTP {status} for {url}")
            body = resp.content
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(body)
            tmp.replace(path)
            return body
        raise FetchError(f"{last_error} for {url} after {MAX_RETRIES} retries")

    def get_text(self, url: str) -> str:
        return decode_bytes(self.get_bytes(url))

    def primary_document_url(self, filing: Filing) -> str:
        return parse_primary_document_url(self.get_text(index_url(filing)))


# ----------------------------------------------------------------- clean ----
SKIP_TAGS = frozenset({"script", "style", "head", "ix:header"})
BLOCK_TAGS = frozenset(
    {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "title"}
)
CELL_TAGS = frozenset({"td", "th"})
VOID_TAGS = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
     "param", "source", "track", "wbr"}
)
_WS_IN_DATA = re.compile(r"[\t\n\r\f\v]")
_SPACES = re.compile(r" {2,}")
_TAB_RUN = re.compile(r"[ \t]*\t[ \t]*")
_BLANKS = re.compile(r"\n{4,}")


def _is_hidden(attrs) -> bool:
    for key, value in attrs:
        if key == "style" and value:
            if "display:none" in "".join(value.lower().split()):
                return True
    return False


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._stack: list[tuple[str, bool]] = []  # (tag, started_skip)
        self._skip = 0
        self._pre = 0

    # -- tags -------------------------------------------------------------
    def handle_starttag(self, tag, attrs):
        self._start(tag, attrs, self_closing=False)

    def handle_startendtag(self, tag, attrs):
        self._start(tag, attrs, self_closing=True)

    def _start(self, tag, attrs, self_closing):
        skip_here = tag in SKIP_TAGS or _is_hidden(attrs)
        if not self._skip and not skip_here:
            self._emit_open(tag)
        if self_closing or tag in VOID_TAGS:
            if not self._skip and not skip_here:
                self._emit_close(tag)
            return
        self._stack.append((tag, skip_here))
        if skip_here:
            self._skip += 1
        if tag == "pre":
            self._pre += 1

    def handle_endtag(self, tag):
        if tag in VOID_TAGS:
            if tag == "br" and not self._skip:
                self.parts.append("\n")
            return
        if not any(t == tag for t, _ in self._stack):
            return
        while self._stack:
            open_tag, started_skip = self._stack.pop()
            if started_skip:
                self._skip -= 1
            elif not self._skip:
                self._emit_close(open_tag)
            if open_tag == "pre":
                self._pre -= 1
            if open_tag == tag:
                break

    def _emit_open(self, tag):
        if tag in BLOCK_TAGS:
            self.parts.append("\n")
        elif tag in CELL_TAGS:
            self.parts.append("\t")

    def _emit_close(self, tag):
        if tag in BLOCK_TAGS and tag != "br":
            self.parts.append("\n")

    # -- content ----------------------------------------------------------
    def handle_data(self, data):
        if self._skip:
            return
        if self._pre:
            self.parts.append(data.replace("\r\n", "\n").replace("\t", " "))
        else:
            self.parts.append(_WS_IN_DATA.sub(" ", data))


def normalize_text(text: str) -> str:
    """Line-level whitespace normalisation shared by HTML and plain-text inputs."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    lines = []
    for line in text.split("\n"):
        line = _TAB_RUN.sub("\t", line)
        line = _SPACES.sub(" ", line)
        lines.append(line.strip(" \t"))
    out = "\n".join(lines)
    out = _BLANKS.sub("\n\n\n", out)
    return out.strip("\n")


def html_to_text(html_doc: str) -> str:
    parser = _TextExtractor()
    parser.feed(html_doc)
    parser.close()
    return normalize_text("".join(parser.parts))


# ----------------------------------------------------------------- build ----
SEPARATOR = "<|endoftext|>"
SAMPLE_BYTES = 20_000_000
PROJECTION_AFTER = 10


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    entries = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def _append_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _print_projection(entries: list[dict], n: int, out=sys.stdout) -> None:
    count = len(entries)
    avg_html = sum(e["html_bytes"] for e in entries) / count
    avg_text = sum(e["text_bytes"] for e in entries) / count
    print(
        f"[projection] after {count} docs: avg html_bytes={avg_html:,.0f} "
        f"avg text_bytes={avg_text:,.0f}; projected for n={n}: "
        f"html={avg_html * n / 1e6:,.1f} MB text={avg_text * n / 1e6:,.1f} MB",
        file=out,
    )


def strip_separator(text: str) -> str:
    """Remove every separator, repeating until none re-forms (e.g. ``<|endo<|endoftext|>ftext|>``)."""
    while SEPARATOR in text:
        text = text.replace(SEPARATOR, "")
    return text


def document_text(url: str, raw: bytes) -> str:
    decoded = decode_bytes(raw)
    looks_html = "<html" in decoded[:5000].lower() or "<body" in decoded[:20000].lower()
    if url.lower().endswith(".txt") and not looks_html:
        text = normalize_text(decoded)
    else:
        text = html_to_text(decoded)
    return strip_separator(text)


def fetch_documents(
    filings: Iterable[Filing], out: Path, client: EdgarClient, n: int, stdout=sys.stdout
) -> list[dict]:
    """Fetch + clean each filing not yet in the manifest. SecBlocked propagates."""
    out = Path(out)
    docs_dir = out / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.jsonl"
    failures_path = out / "failures.jsonl"
    entries = _read_jsonl(manifest_path)
    done = {e["adsh"] for e in entries}
    projected = len(entries) >= PROJECTION_AFTER
    if projected:
        _print_projection(entries, n, stdout)

    for filing in filings:
        if filing.adsh in done:
            continue
        url = None
        try:
            url = client.primary_document_url(filing)
            raw = client.get_bytes(url)
            text = document_text(url, raw)
            if not text.strip():
                raise FetchError(f"empty text after cleaning {url}")
        except SecBlocked:
            raise
        except (PrimaryDocNotFound, FetchError) as exc:
            _append_jsonl(
                failures_path,
                {
                    "adsh": filing.adsh,
                    "cik": filing.cik,
                    "name": filing.name,
                    "url": url,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            print(f"[skip] {filing.adsh} {filing.name}: {type(exc).__name__}: {exc}", file=stdout)
            continue

        data = text.encode("utf-8")
        (docs_dir / f"{filing.adsh}.txt").write_bytes(data)
        record = {
            "adsh": filing.adsh,
            "cik": filing.cik,
            "name": filing.name,
            "filed": filing.filed,
            "url": url,
            "html_bytes": len(raw),
            "text_bytes": len(data),
            "sha256_text": hashlib.sha256(data).hexdigest(),
        }
        _append_jsonl(manifest_path, record)
        entries.append(record)
        done.add(filing.adsh)
        print(f"[ok] {len(entries)} {filing.adsh} {filing.name} text_bytes={len(data):,}", file=stdout)
        if not projected and len(entries) >= PROJECTION_AFTER:
            _print_projection(entries, n, stdout)
            projected = True
    return entries


def _adsh_hash(adsh: str) -> int:
    return int(hashlib.sha256(adsh.encode("utf-8")).hexdigest()[:8], 16)


def is_heldout(adsh: str) -> bool:
    """Held-out membership depends only on the accession number, never on cleaned text."""
    return _adsh_hash(adsh) % 10 == 0


def write_splits(out: Path, sample_bytes: int = SAMPLE_BYTES, stdout=sys.stdout) -> dict:
    """Deterministic train/held-out split of the manifest documents."""
    out = Path(out)
    by_adsh: dict[str, dict] = {}
    for entry in _read_jsonl(out / "manifest.jsonl"):
        by_adsh[entry["adsh"]] = entry
    train_docs: list[str] = []
    heldout_docs: list[str] = []
    # Ordered by hash, not raw adsh: the adsh prefix is the filing agent's CIK, so raw
    # order would fill the size-capped sample with one agent's HTML generator.
    for adsh in sorted(by_adsh, key=lambda a: (_adsh_hash(a), a)):
        text = (out / "docs" / f"{adsh}.txt").read_text(encoding="utf-8")
        if SEPARATOR in text:
            raise ValueError(f"docs/{adsh}.txt contains the separator {SEPARATOR!r}")
        (heldout_docs if is_heldout(adsh) else train_docs).append(text)

    joiner = f"\n{SEPARATOR}\n"

    def _join(docs: list[str]) -> str:
        return joiner.join(docs) + ("\n" if docs else "")

    sample: list[str] = []
    size = 0
    for doc in train_docs:
        added = len(doc.encode("utf-8")) + (len(joiner.encode("utf-8")) if sample else 0)
        if size + added + 1 > sample_bytes:  # +1 for the trailing newline
            break
        sample.append(doc)
        size += added

    outputs = {
        "train.txt": _join(train_docs),
        "heldout.txt": _join(heldout_docs),
        "train_sample_20mb.txt": _join(sample),
    }
    sizes = {}
    for name, content in outputs.items():
        data = content.encode("utf-8")
        (out / name).write_bytes(data)
        sizes[name] = len(data)
    print(
        f"[split] train docs={len(train_docs)} bytes={sizes['train.txt']:,}; "
        f"heldout docs={len(heldout_docs)} bytes={sizes['heldout.txt']:,}; "
        f"sample docs={len(sample)} bytes={sizes['train_sample_20mb.txt']:,}",
        file=stdout,
    )
    return {
        "train_docs": len(train_docs),
        "heldout_docs": len(heldout_docs),
        "sample_docs": len(sample),
        **sizes,
    }


# ----------------------------------------------------------------- train ----
PROGRESS_EVERY = 500


def split_documents(text: str) -> list[str]:
    """Split a split file written by ``write_splits`` back into its documents.

    The ``<|endoftext|>`` separator lines are removed; a document that still contains the
    separator would let it reach training as text, so that is an error.
    """
    if not text:
        return []
    docs = text.split(f"\n{SEPARATOR}\n")
    if docs[-1].endswith("\n"):
        docs[-1] = docs[-1][:-1]
    for i, doc in enumerate(docs):
        if SEPARATOR in doc:
            raise ValueError(f"document {i} contains the separator {SEPARATOR!r}; corpus is malformed")
    return docs


def evaluate(tok: RegexTokenizer, docs: list[str]) -> dict:
    """Bytes/token for ``tok`` (and cl100k_base if tiktoken is installed) plus round-trip check."""
    total_bytes = sum(len(doc.encode("utf-8")) for doc in docs)
    raphi_tokens = 0
    roundtrip_failures = 0
    for doc in docs:
        ids = tok.encode(doc)
        raphi_tokens += len(ids)
        if tok.decode(ids) != doc:
            roundtrip_failures += 1
    result: dict = {
        "heldout_docs": len(docs),
        "heldout_bytes": total_bytes,
        "raphi_tokens": raphi_tokens,
        "raphi_bytes_per_token": total_bytes / raphi_tokens if raphi_tokens else None,
        "roundtrip_failures": roundtrip_failures,
        "cl100k_tokens": None,
        "cl100k_bytes_per_token": None,
    }
    try:
        import tiktoken
    except ImportError:
        return result
    enc = tiktoken.get_encoding("cl100k_base")
    cl_tokens = sum(len(enc.encode_ordinary(doc)) for doc in docs)
    result["cl100k_tokens"] = cl_tokens
    result["cl100k_bytes_per_token"] = total_bytes / cl_tokens if cl_tokens else None
    return result


def train_tokenizer(
    corpus: Path, vocab_size: int, out: str, verbose: bool = False, stdout=None
) -> dict:
    """Train on ``train_sample_20mb.txt``, save ``{out}.model/.vocab``, evaluate on ``heldout.txt``."""
    stdout = sys.stdout if stdout is None else stdout
    corpus = Path(corpus)
    train_docs = split_documents((corpus / "train_sample_20mb.txt").read_text(encoding="utf-8"))
    heldout_docs = split_documents((corpus / "heldout.txt").read_text(encoding="utf-8"))
    if not train_docs:
        raise ValueError(f"no training documents in {corpus / 'train_sample_20mb.txt'}")
    text = "\n".join(train_docs)
    print(
        f"[train] {len(train_docs)} docs, {len(text.encode('utf-8')):,} bytes, "
        f"vocab_size={vocab_size}",
        file=stdout,
    )

    t0 = time.monotonic()

    def on_merge(done: int, total: int) -> None:
        if done % PROGRESS_EVERY == 0 or done == total:
            print(f"[train] merge {done}/{total} elapsed {time.monotonic() - t0:,.1f}s", file=stdout)

    tok = RegexTokenizer(GPT4_SPLIT_PATTERN)
    tok.train(text, vocab_size, verbose=verbose, on_merge=on_merge)
    special_id = 256 + len(tok.merges)
    if special_id != vocab_size:
        print(
            f"[train] stopped early after {len(tok.merges)} merges (no pairs left); "
            f"{SEPARATOR} gets id {special_id}",
            file=stdout,
        )
    tok.register_special_tokens({SEPARATOR: special_id})
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))
    print(f"[train] done in {time.monotonic() - t0:,.1f}s; wrote {out}.model and {out}.vocab", file=stdout)

    result = evaluate(tok, heldout_docs)
    result = {
        "vocab_size": vocab_size,
        "total_ids": special_id + 1,
        "merges": len(tok.merges),
        "special_tokens": {SEPARATOR: special_id},
        "train_docs": len(train_docs),
        **result,
    }
    Path(f"{out}.eval.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    bpt = result["raphi_bytes_per_token"]
    print(
        f"[eval] heldout docs={result['heldout_docs']} bytes={result['heldout_bytes']:,} "
        f"raphi tokens={result['raphi_tokens']:,} bytes/token="
        f"{'n/a' if bpt is None else f'{bpt:.3f}'}",
        file=stdout,
    )
    if result["cl100k_tokens"] is None:
        print("[eval] cl100k comparison skipped: tiktoken not installed", file=stdout)
    else:
        cl_bpt = result["cl100k_bytes_per_token"]
        print(
            f"[eval] cl100k tokens={result['cl100k_tokens']:,} bytes/token="
            f"{'n/a' if cl_bpt is None else f'{cl_bpt:.3f}'}",
            file=stdout,
        )
    print(f"[eval] roundtrip failures={result['roundtrip_failures']}; wrote {out}.eval.json", file=stdout)
    return result


# ------------------------------------------------------------------- cli ----
def main(argv: Optional[list[str]] = None, client: Optional[EdgarClient] = None) -> int:
    parser = argparse.ArgumentParser(description="SEC 10-K tokenizer corpus builder and trainer.")
    sub = parser.add_subparsers(dest="command", required=True)

    fetch_p = sub.add_parser("fetch", help="select, fetch and clean 10-Ks; write splits")
    fetch_p.add_argument("--n", type=int, default=200, help="number of filings to select")
    fetch_p.add_argument("--out", type=Path, default=Path("data/tokenizer_corpus"))
    fetch_p.add_argument("--data-dir", type=Path, default=Path("data"))
    fetch_p.add_argument("--cache-dir", type=Path, default=None, help="default: <out>/http_cache")
    fetch_p.add_argument("--rate", type=float, default=8.0, help="max requests/second (<= 8)")
    fetch_p.add_argument("--dry-run", action="store_true", help="print selection, no network")

    train_p = sub.add_parser("train", help="train the RAPHI tokenizer and evaluate on held-out")
    train_p.add_argument("--corpus", type=Path, default=Path("data/tokenizer_corpus"))
    train_p.add_argument("--vocab-size", type=int, default=16384)
    train_p.add_argument("--out", type=str, default="data/tokenizer_corpus/raphi",
                         help="output prefix for .model/.vocab/.eval.json")
    train_p.add_argument("--verbose", action="store_true", help="print every merge")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.command == "train":
        try:
            result = train_tokenizer(args.corpus, args.vocab_size, args.out, verbose=args.verbose)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if result["roundtrip_failures"]:
            print(f"error: round-trip failures: {result['roundtrip_failures']}", file=sys.stderr)
            return 3
        return 0

    filings = select_filings(args.data_dir, args.n)
    if args.dry_run:
        for f in filings:
            print(f"{f.adsh}\t{f.cik}\t{f.name}\t{f.filed}")
        print(f"selected {len(filings)} filings")
        return 0

    if client is None:
        cache_dir = args.cache_dir or (args.out / "http_cache")
        try:
            client = EdgarClient.from_env(cache_dir=cache_dir, rate_per_sec=args.rate)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    try:
        fetch_documents(filings, args.out, client, args.n)
    except SecBlocked as exc:
        print(f"ABORT: {exc}", file=sys.stderr)
        return 3
    write_splits(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
