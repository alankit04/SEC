"""Which part of a document speaks to a focus: whole-sentence passages, ranked."""
from __future__ import annotations

import re

_PASSAGE_LIMIT = 700


_SENTENCE_END = re.compile(r"[.?!](?=\s)|\n")


def _clip_to_sentences(text: str, limit: int) -> str:
    """Clip ``text`` to at most ``limit`` characters without cutting a word.

    Prefers the last complete sentence (terminator ". ", "? ", "! " or newline)
    within the limit; otherwise the last whitespace; only hard-cuts when the
    text has no whitespace at all."""
    text = text or ""
    if len(text) <= limit:
        return text
    # Look one character past the limit so a terminator sitting exactly at the
    # limit (followed by whitespace) still counts as a sentence end.
    window = text[:limit + 1]
    sentence_end = -1
    for m in _SENTENCE_END.finditer(window):
        end = m.end() if m.group() != "\n" else m.start()
        if end <= limit:
            sentence_end = end
    if sentence_end > 0:
        return text[:sentence_end].rstrip()
    ws = max(window.rfind(" "), window.rfind("\t"), window.rfind("\n"))
    if ws > 0:
        return text[:ws].rstrip()
    return text[:limit]


def _sentence_start(text: str, i: int) -> int:
    """Index just after the sentence boundary preceding position ``i``."""
    start = 0
    for m in _SENTENCE_END.finditer(text, 0, i):
        start = m.end()
    return start


def _sentence_end(text: str, i: int) -> int:
    """Index just after the sentence terminator at or following position ``i``."""
    m = _SENTENCE_END.search(text, i)
    if m is None:
        return len(text)
    return m.end() if m.group() != "\n" else m.start()


# A passage containing the whole focus phrase outranks any passage that only holds
# some of its words; otherwise a passage scores one point per distinct focus word.
PHRASE_SCORE = 10
_MAX_HITS_PER_TERM = 200


def _stem(term: str) -> str:
    """Crude singular form so 'losses'/'loss' and 'risks'/'risk' match each other."""
    if term.endswith("ies") and len(term) > 5:
        return term[:-3]
    if term.endswith("es") and len(term) > 5:
        return term[:-2]
    if term.endswith("s") and len(term) > 4 and not term.endswith("ss"):
        return term[:-1]
    return term


def _focus_patterns(focus: str):
    terms = [t.strip().lower() for t in re.split(r"[\s,;]+", focus) if len(t.strip()) >= 4]
    stems = list(dict.fromkeys(_stem(re.sub(r"[^\w-]", "", t)) for t in terms))
    stems = [s for s in stems if s]
    term_res = [re.compile(rf"\b{re.escape(s)}\w*", re.IGNORECASE) for s in stems]
    phrase_re = (re.compile(r"\b" + r"\w*\W+".join(re.escape(s) for s in stems) + r"\w*",
                            re.IGNORECASE)
                 if len(stems) > 1 else None)
    return term_res, phrase_re


def _passage_at(text: str, i: int, length: int, window: int) -> str:
    a = _sentence_start(text, i)
    if i - a > window // 2:
        # The sentence lead-in is too long to keep the hit inside the capped
        # passage: start at a word boundary near the hit instead.
        ws = text.find(" ", i - window // 2, i)
        a = ws + 1 if ws != -1 else i
    b = _sentence_end(text, i + length)
    return _clip_to_sentences(re.sub(r"\s+", " ", text[a:b]).strip(), _PASSAGE_LIMIT)


def _find_passages(text: str, focus: str, *, window: int = 500,
                   max_passages: int = 4) -> tuple[int, str]:
    """Rank whole-sentence passages around focus matches by relevance.

    Returns (best score, passages joined best-first). Score: PHRASE_SCORE when the
    passage holds the whole focus phrase (singular/plural-insensitive), plus one
    per distinct focus word it contains. (0, "") when no focus word occurs —
    there is no cover-page fallback."""
    term_res, phrase_re = _focus_patterns(focus)
    if not text or not term_res:
        return 0, ""
    hits: list[tuple[int, int]] = []
    if phrase_re is not None:
        hits += [(m.start(), m.end() - m.start())
                 for m in list(phrase_re.finditer(text))[:_MAX_HITS_PER_TERM]]
    for term_re in term_res:
        for n, m in enumerate(term_re.finditer(text)):
            if n >= _MAX_HITS_PER_TERM:
                break
            hits.append((m.start(), m.end() - m.start()))

    candidates = []
    seen_positions: set[int] = set()
    for i, length in sorted(hits):
        if i in seen_positions:
            continue
        seen_positions.add(i)
        passage = _passage_at(text, i, length, window)
        score = sum(1 for term_re in term_res if term_re.search(passage))
        if phrase_re is not None and phrase_re.search(passage):
            score += PHRASE_SCORE
        candidates.append((score, i, passage))

    candidates.sort(key=lambda c: (-c[0], c[1]))
    chosen, used = [], []
    for score, i, passage in candidates:
        if all(abs(i - u) > window for u in used) and passage not in chosen:
            chosen.append(passage)
            used.append(i)
        if len(chosen) >= max_passages:
            break
    if not chosen:
        return 0, ""
    return candidates[0][0], " ... ".join(chosen)


def _is_strong_match(score: int, focus: str) -> bool:
    """Whole phrase for a multi-word focus; any hit for a one-word focus."""
    term_res, phrase_re = _focus_patterns(focus)
    return score >= (PHRASE_SCORE if phrase_re is not None else 1)


def _extract_passages(text: str, focus: str, *, window: int = 500, max_passages: int = 4) -> str:
    """Best-ranked passages for the focus, or "" when no focus word occurs."""
    return _find_passages(text, focus, window=window, max_passages=max_passages)[1]
