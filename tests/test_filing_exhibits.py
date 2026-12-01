"""Filing text from exhibits, and a clean, complete filing-text reader.

A 40-F's main document is only a cover; the annual information form (risk factors)
and MD&A are exhibits. 6-Ks carry their content in exhibit 99.x, and some 10-Ks put
the MD&A in exhibit 13. When the main document has no passage on the focus, the
substantive exhibits are searched. Every document is searched in full, not cut at a
character limit, and the hidden inline-XBRL header never reaches the text.
"""
import pytest

import backend.edgar_live as edgar
import raphi.orchestrators.evidence_resolver as er
from raphi.orchestrators.state import EvidenceRequest, WorkflowState

CIK = "0001594805"
ACCN = "0001594805-19-000010"
BASE = "https://www.sec.gov/Archives/edgar/data/1594805/000159480519000010/"


@pytest.fixture(autouse=True)
def _clear_cache():
    edgar._cache.clear()
    yield
    edgar._cache.clear()


# ── cleaning ─────────────────────────────────────────────────────────────────

def test_clean_text_drops_the_hidden_inline_xbrl_header():
    raw = ('<html><body><div style="display:none"><ix:header><ix:hidden>'
           'http://fasb.org/us-gaap/2025#DerivativeAssets</ix:hidden></ix:header></div>'
           '<p>Risk Factors</p></body></html>')
    text = edgar.clean_filing_html(raw)
    assert "fasb.org" not in text
    assert "Risk Factors" in text


def test_clean_text_drops_style_script_and_head():
    raw = ("<html><head><title>t</title><style>.a{color:red}</style></head>"
           "<body><script>var x=1;</script><p>Liquidity</p></body></html>")
    text = edgar.clean_filing_html(raw)
    assert text == "Liquidity"


def test_clean_text_decodes_numeric_and_named_entities():
    text = edgar.clean_filing_html("<p>Company&#8217;s&#160;supplier &amp; customer</p>")
    assert text == "Company’s supplier & customer"


# ── documents in a filing ────────────────────────────────────────────────────

SHOP_INDEX = {"directory": {"item": [
    {"name": f"{ACCN}-index-headers.html", "size": ""},
    {"name": f"{ACCN}-index.html", "size": ""},
    {"name": f"{ACCN}.txt", "size": ""},
    {"name": f"{ACCN}-xbrl.zip", "size": "260083"},
    {"name": "exhibit11annualinformation.htm", "size": "682553"},
    {"name": "exhibit12financialstatemen.htm", "size": "956875"},
    {"name": "exhibit13mda2018.htm", "size": "977069"},
    {"name": "exhibit231consentofpwcllp.htm", "size": "7107"},
    {"name": "exhibit311302soxceoandcfo.htm", "size": "18490"},
    {"name": "exhibit321906soxceoandcfo.htm", "size": "13830"},
    {"name": "FilingSummary.xml", "size": "58715"},
    {"name": "Financial_Report.xlsx", "size": "115370"},
    {"name": "form40-f2018.htm", "size": "80345"},
    {"name": "pwca08.jpg", "size": "5716"},
    {"name": "R1.htm", "size": "25132"},
]}}


def test_filing_documents_are_listed_from_the_index(monkeypatch):
    monkeypatch.setattr(edgar, "_get",
                        lambda url, **kw: SHOP_INDEX if url == BASE + "index.json" else None)
    docs = edgar.get_filing_documents(ACCN, CIK)
    assert {"name": "exhibit13mda2018.htm", "size": 977069,
            "url": BASE + "exhibit13mda2018.htm"} in docs


def test_filing_documents_empty_when_index_unavailable(monkeypatch):
    monkeypatch.setattr(edgar, "_get", lambda url, **kw: None)
    assert edgar.get_filing_documents(ACCN, CIK) == []


def test_substantive_exhibits_skip_cover_consents_certifications_and_viewer_files(monkeypatch):
    monkeypatch.setattr(edgar, "_get", lambda url, **kw: SHOP_INDEX)
    docs = edgar.get_filing_documents(ACCN, CIK)
    names = [d["name"] for d in edgar.substantive_exhibits(docs, "form40-f2018.htm")]
    assert names == ["exhibit13mda2018.htm", "exhibit12financialstatemen.htm",
                     "exhibit11annualinformation.htm"]


@pytest.mark.parametrize("name", ["ex-99_1.htm", "d123dex991.htm", "ex13.htm", "a10-kexhibit13.htm"])
def test_substantive_exhibits_keep_press_releases_and_annual_report_exhibits(name):
    docs = [{"name": name, "size": 50000, "url": BASE + name}]
    assert edgar.substantive_exhibits(docs, "main.htm") == docs


# ── reading one document ─────────────────────────────────────────────────────

def test_document_text_is_cached_per_document(monkeypatch):
    bodies = {BASE + "form40-f2018.htm": "<p>cover only</p>",
              BASE + "exhibit11annualinformation.htm": "<p>Risk factors: competition</p>"}
    monkeypatch.setattr(edgar, "_get_text", lambda url: bodies.get(url))
    assert edgar.get_document_text(ACCN, CIK, "form40-f2018.htm") == "cover only"
    assert (edgar.get_document_text(ACCN, CIK, "exhibit11annualinformation.htm")
            == "Risk factors: competition")


def test_filing_text_cache_respects_the_requested_length(monkeypatch):
    long_body = "<p>" + "Sentence one is here. " * 1000 + "</p>"
    monkeypatch.setattr(edgar, "_get_text", lambda url: long_body)
    short = edgar.get_filing_text(ACCN, CIK, primary_doc="form40-f2018.htm", max_chars=100)
    full = edgar.get_filing_text(ACCN, CIK, primary_doc="form40-f2018.htm", max_chars=None)
    assert len(short) <= 100
    assert len(full) > 20000


# ── the resolver searches exhibits when the main document has nothing ────────

FILING = {"ticker": "SHOP", "cik": CIK, "form": "40-F", "filed": "2019-02-12",
          "accession": ACCN, "primary_doc": "form40-f2018.htm",
          "documents_url": BASE, "sec_url": "https://www.sec.gov/cgi-bin/browse-edgar"}


def _state():
    return WorkflowState(run_id="r", user_query="q", intent="agentic", risk_class="medium",
                         entities=[], tickers=["SHOP"], validated_tickers=["SHOP"])


def _req(focus="competition"):
    return EvidenceRequest(kind="filing_disclosure", subject="SHOP", focus=focus,
                           discriminates=["H1"])


def _wire(monkeypatch, *, main, exhibits):
    """main: text of the main document; exhibits: {name: text}."""
    fetched = []
    monkeypatch.setattr(er, "call_tool", lambda name, **kw: [dict(FILING)])

    def fake_main(accession, cik, *, primary_doc=None, max_chars=8000):
        fetched.append(("main", primary_doc, max_chars))
        return main

    def fake_docs(accession, cik):
        fetched.append(("index",))
        return [{"name": n, "size": 100000 - i, "url": BASE + n}
                for i, n in enumerate(exhibits)]

    def fake_doc_text(accession, cik, name):
        fetched.append(("exhibit", name))
        return exhibits[name]

    monkeypatch.setattr(edgar, "get_filing_text", fake_main)
    monkeypatch.setattr(edgar, "get_filing_documents", fake_docs)
    monkeypatch.setattr(edgar, "get_document_text", fake_doc_text)
    return fetched


def test_passage_found_in_an_exhibit_when_the_main_document_is_a_cover(monkeypatch):
    _wire(monkeypatch, main="Form 40-F cover page. Commission file number 001-37400.",
          exhibits={"exhibit13mda2018.htm": "Revenue grew. Merchant solutions expanded.",
                    "exhibit11annualinformation.htm":
                        "Risk Factors. We face intense competition from larger companies."})
    resolved = er.resolve(_req(), _state())
    assert resolved.unavailable is None
    assert "We face intense competition from larger companies." in resolved.observation_text
    assert "40-F filed 2019-02-12, exhibit exhibit11annualinformation.htm" in resolved.observation_text
    assert resolved.packets[0]["url"] == BASE + "exhibit11annualinformation.htm"


def test_exhibits_are_not_read_when_the_main_document_answers(monkeypatch):
    fetched = _wire(monkeypatch, main="We face intense competition in commerce software.",
                    exhibits={"exhibit11annualinformation.htm": "unused"})
    er.resolve(_req(), _state())
    assert [f[0] for f in fetched] == ["main"]


def test_the_main_document_is_searched_in_full(monkeypatch):
    fetched = _wire(monkeypatch,
                    main="Filler sentence about nothing. " * 8000
                         + "We face intense competition late in the document.",
                    exhibits={})
    resolved = er.resolve(_req(), _state())
    assert fetched[0] == ("main", "form40-f2018.htm", None)
    assert "intense competition late in the document" in resolved.observation_text


def test_no_passage_in_any_document_is_no_matching_passage(monkeypatch):
    fetched = _wire(monkeypatch, main="Cover page only.",
                    exhibits={"exhibit13mda2018.htm": "Revenue grew."})
    resolved = er.resolve(_req(), _state())
    assert resolved.unavailable.reason == "no_matching_passage"
    assert ("exhibit", "exhibit13mda2018.htm") in fetched


def test_no_text_in_any_document_is_no_filing_text(monkeypatch):
    _wire(monkeypatch, main="", exhibits={"exhibit13mda2018.htm": ""})
    resolved = er.resolve(_req(), _state())
    assert resolved.unavailable.reason == "no_filing_text"
