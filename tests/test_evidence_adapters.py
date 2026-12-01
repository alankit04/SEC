"""P2: the new evidence kinds, and tiering, precedence, staleness, duplicates, contradiction."""
from datetime import date
from types import SimpleNamespace as NS

import pytest

import raphi.orchestrators.evidence_resolver as er
from backend import edgar_live, market_data, point_in_time, web_citations, web_research
from backend.raphi_mcp_server import call_in_process
from raphi.brain.scripted import ScriptedBrain
from raphi.evidence import screen
from raphi.evidence.contract import Evidence, Fact, Source, tier_of
from raphi.orchestrators.react_loop import run_react_loop

TODAY = date(2026, 11, 30)
LATEST = [{"form": "10-Q", "report_date": "2026-09-30"}, {"form": "10-K", "report_date": "2025-12-31"}]


@pytest.fixture(autouse=True)
def today(monkeypatch):
    monkeypatch.setattr(screen, "_today", lambda: TODAY)
    monkeypatch.delenv("RAPHI_FIRECRAWL", raising=False)


def req(kind, focus="rate case", subject="DUK"):
    return NS(kind=kind, subject=subject, focus=focus)


def resolve(monkeypatch, kind, tools, focus="rate case"):
    calls = []

    def call(name, **kw):
        calls.append((name, kw))
        out = tools.get(name, {"error": f"no {name}"})
        return out(**kw) if callable(out) else out
    monkeypatch.setattr(er, "call_tool", call)
    return er.resolve(req(kind, focus), NS(as_of=None)), calls


# ── debt_and_leverage ────────────────────────────────────────────────────────

def fact(val, end, start=None, form="10-Q", filed="2026-11-05", accn="a"):
    return {"val": val, "end": end, **({"start": start} if start else {}), "form": form, "filed": filed, "accn": accn}


def company(**concepts):
    return {"facts": {"us-gaap": {k: {"units": {"USD": v}} for k, v in concepts.items()}}}


FULL = company(
    Assets=[fact(1000, "2026-09-30")], LongTermDebtNoncurrent=[fact(600, "2026-09-30"), fact(1, "2026-06-30")],
    LongTermDebtCurrent=[fact(50, "2026-09-30")], ShortTermBorrowings=[fact(25, "2026-09-30")],
    StockholdersEquity=[fact(300, "2026-09-30")],
    InterestExpense=[fact(40, "2025-12-31", "2025-01-01", "10-K", "2026-02-26", "k")],
    OperatingIncomeLoss=[fact(100, "2025-12-31", "2025-01-01", "10-K", "2026-02-26", "k")])


def test_debt_is_added_up_from_one_date_and_says_how():
    out = point_in_time.debt_from_facts(FULL, "2026-11-30")
    facts = {f["name"]: (f["value"], f["period"]) for f in out["facts"]}
    assert facts["total_debt"] == (675, "2026-09-30") and facts["interest_coverage"] == (2.5, "FY2025-12-31")
    assert facts["debt_to_equity"][0] == 2.25 and facts["interest_expense"][0] == 40
    assert "Total debt (as of 2026-09-30): 675 USD = long-term debt 600 + current maturities 50 + short-term borrowings 25" in out["summary"]
    assert out["report_date"] == "2026-09-30" and out["accession"] == "a"


def test_old_figures_and_future_filings_are_left_out():
    old = company(Assets=[fact(1, "2026-09-30")], LongTermDebt=[fact(9, "2014-06-30", filed="2014-08-01")],
                  InterestExpense=[fact(4, "2023-09-30", "2022-10-01", "10-K", "2023-11-03")])
    assert "summary" not in point_in_time.debt_from_facts(old, "2026-11-30")
    assert "summary" not in point_in_time.debt_from_facts(FULL, "2026-01-01")


def test_figures_in_different_currencies_are_not_combined():
    mixed = company(Assets=[fact(1000, "2026-09-30")], LongTermDebtNoncurrent=[fact(600, "2026-09-30")])
    mixed["facts"]["us-gaap"]["LongTermDebtCurrent"] = {"units": {"EUR": [fact(50, "2026-09-30")]}}
    facts = {f["name"]: f["value"] for f in point_in_time.debt_from_facts(mixed, "2026-11-30")["facts"]}
    assert facts["total_debt"] == 600


def test_debt_evidence_is_tier_one_and_stale_when_a_newer_period_was_filed(monkeypatch):
    result = {**point_in_time.debt_from_facts(FULL, "2026-11-30"), "url": "https://www.sec.gov/Archives/edgar/data/1/000000000026000001/"}
    out, _ = resolve(monkeypatch, "debt_and_leverage", {"debt_and_leverage": result, "sec_filings": LATEST})
    item = out.items[0]
    assert item.status == "ok" and item.source.tier == 1 and {f.name for f in item.facts} >= {"total_debt", "interest_coverage"}
    newer = [{"form": "10-K", "report_date": "2026-12-31"}]
    out, _ = resolve(monkeypatch, "debt_and_leverage", {"debt_and_leverage": result, "sec_filings": newer})
    assert out.items[0].status == "stale" and "STALE" in out.observation_text


@pytest.mark.parametrize("result,reason", [({"error": "x"}, "tool_error"), ({"as_of": "x"}, "empty_result"), (None, "tool_error")])
def test_no_debt_figures_is_unavailable(monkeypatch, result, reason):
    out, _ = resolve(monkeypatch, "debt_and_leverage", {"debt_and_leverage": result, "sec_filings": []})
    assert out.unavailable.reason == reason


# ── filing_search ────────────────────────────────────────────────────────────

def hit(form="10-Q", filed="2026-11-05", period="2026-09-30", acc="0001326160-26-000051", ftype=None):
    return {"form": form, "filed": filed, "report_date": period, "accession": acc, "cik": "0001326160", "document": "d.htm",
            "file_type": ftype or form, "url": f"https://www.sec.gov/Archives/edgar/data/1326160/{acc.replace('-', '')}/d.htm"}


def test_each_filing_found_is_its_own_evidence_with_its_own_currency(monkeypatch):
    monkeypatch.setattr(edgar_live, "get_document_text", lambda a, c, d: f"The rate case in {a} was settled. Other words.")
    hits = [hit(), hit(filed="2026-08-04", period="2026-06-30", acc="0001326160-26-000040"),
            hit("8-K", "2026-11-17", "2026-11-17", "0001326160-26-000060", "EX-99.1"), hit(ftype="EX-10.1", acc="x"),
            hit("10-K", "2025-02-26", "2024-12-31", "0001326160-25-000001")]
    out, calls = resolve(monkeypatch, "filing_search", {"edgar_search_fulltext": hits, "sec_filings": LATEST})
    assert [(i.source.doc_type, i.status) for i in out.items] == [("8-K", "ok"), ("10-Q", "ok"), ("10-K", "stale")]
    assert all(i.source.tier == 1 and "rate case" in i.passage for i in out.items)
    assert calls[0][0] == "edgar_search_fulltext" and calls[0][1]["ticker"] == "DUK"


def test_no_hits_or_unreadable_filings_are_unavailable(monkeypatch):
    out, _ = resolve(monkeypatch, "filing_search", {"edgar_search_fulltext": []})
    assert out.unavailable.reason == "no_matching_passage"
    monkeypatch.setattr(edgar_live, "get_document_text", lambda *a: (_ for _ in ()).throw(OSError("down")))
    out, _ = resolve(monkeypatch, "filing_search", {"edgar_search_fulltext": [hit()], "sec_filings": LATEST})
    assert out.unavailable.reason == "no_matching_passage"


def test_full_text_search_reads_edgars_current_answer(monkeypatch):
    sent = []
    row = {"_id": "0001326160-26-000026:duk-20260331.htm", "_source": {
        "ciks": ["0001326160", "0000020290"], "display_names": ["DUKE (CIK 0001326160)"], "form": "10-Q",
        "file_date": "2026-05-05", "period_ending": "2026-03-31", "file_type": "10-Q"}}

    def get(url, params=None, **k):
        sent.append(params)
        return {"hits": {"hits": [] if params["q"].startswith('"') else [row]}}
    monkeypatch.setattr(edgar_live, "_get", get)
    monkeypatch.setattr(edgar_live, "_cik_from_ticker", lambda t: "0001326160")
    monkeypatch.setattr(edgar_live, "_cached", lambda *a: None)
    out = call_in_process("edgar_search_fulltext", query="credit rating", ticker="DUK", days=400)
    assert [p["q"] for p in sent] == ['"credit rating"', "credit rating"] and sent[0]["ciks"] == "0001326160"
    assert out[0]["accession"] == "0001326160-26-000026" and out[0]["document"] == "duk-20260331.htm"
    assert out[0]["url"].endswith("/1326160/000132616026000026/duk-20260331.htm") and out[0]["filed"] == "2026-05-05"


# ── news ─────────────────────────────────────────────────────────────────────

def story(title, day, publisher="Reuters", url=None):
    return {"title": title, "published_at": f"{day}T00:00:00+00:00", "publisher": publisher,
            "url": url or f"https://finance.yahoo.com/news/{title.replace(' ', '-')}"}


def test_news_is_filtered_to_the_focus_dated_and_tiered(monkeypatch):
    items = [story("Duke rate case denied", "2026-11-20"), story("Duke opens a park", "2026-11-21"),
             story("Old rate case filed", "2026-05-01"), story("Rate case opinion", "2026-11-25", "Motley Fool")]
    out, _ = resolve(monkeypatch, "news", {"stock_news": {"items": items, "retrieved_at": "2026-11-30"}})
    assert [(i.passage, i.status, i.source.tier) for i in out.items] == [
        ("Duke rate case denied", "ok", 3), ("Old rate case filed", "stale", 3), ("Rate case opinion", "ok", 4)]


@pytest.mark.parametrize("payload,reason", [({"error": "down"}, "tool_error"), ({"items": []}, "no_matching_passage")])
def test_no_news_is_unavailable(monkeypatch, payload, reason):
    out, _ = resolve(monkeypatch, "news", {"stock_news": payload})
    assert out.unavailable.reason == reason


def test_yahoos_nested_news_shape_is_read(monkeypatch):
    nested = {"id": "1", "content": {"title": "T", "summary": "S", "pubDate": "2026-11-20T10:00:00Z",
              "provider": {"displayName": "Reuters"}, "canonicalUrl": {"url": "https://finance.yahoo.com/n"}}}
    monkeypatch.setattr(market_data.yf, "Ticker", lambda t: NS(news=[nested]))
    n = market_data.MarketData().stock_news("DUK")[0]
    assert (n["title"], n["publisher"], n["url"], n["published_at"][:10], n["summary"]) == (
        "T", "Reuters", "https://finance.yahoo.com/n", "2026-11-20", "S")


# ── web_research ─────────────────────────────────────────────────────────────

def test_the_citation_index_is_used_first_and_inherits_the_originals_tier(monkeypatch):
    rows = [{"url": "https://www.sec.gov/Archives/edgar/data/1/2/x.htm", "text": "The rate case ended.", "published_at": "2026-10-01"},
            {"url": "https://www.reuters.com/x", "text": "A rate case was lost.", "published_at": "2024-01-01"},
            {"url": "https://blog.example.com/x", "text": "My rate case view.", "published_at": ""}]
    out, calls = resolve(monkeypatch, "web_research", {"web_citations": {"results": rows}})
    assert [(i.source.tier, i.status) for i in out.items] == [(1, "ok"), (3, "stale"), (4, "stale")]
    assert [c[0] for c in calls] == ["web_citations"]


def test_firecrawl_is_not_called_while_switched_off(monkeypatch):
    out, calls = resolve(monkeypatch, "web_research", {"web_citations": {"results": []}, "web_research": {"results": []}})
    assert [c[0] for c in calls] == ["web_citations"] and out.unavailable.reason == "no_matching_passage"


def test_firecrawl_is_the_fallback_when_switched_on(monkeypatch):
    monkeypatch.setenv("RAPHI_FIRECRAWL", "1")
    page = {"url": "https://www.ncuc.gov/b", "publisher": "ncuc.gov", "published": "2026-10-01", "tier": 1, "raw_excerpt": "rate case"}
    out, calls = resolve(monkeypatch, "web_research", {"web_citations": {"error": "x"}, "web_research": {"results": [page]}})
    assert [c[0] for c in calls] == ["web_citations", "web_research"] and out.items[0].source.tier == 2


def test_the_library_never_asks_the_citation_index_to_refresh(monkeypatch):
    seen = {}
    monkeypatch.setattr(web_citations, "search_citations", lambda q, **k: seen.update(k) or {"results": []})
    call_in_process("web_citations", query="x", ticker="DUK")
    assert seen["refresh_if_missing"] is False


# ── tiering ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("url,publisher,tier", [
    ("https://www.sec.gov/Archives/edgar/data/1/2/x.htm", "", 1), ("https://www.sec.gov/newsroom/x", "", 2),
    ("https://www.ferc.gov/x", "", 2), ("https://www.reuters.com/x", "", 3), ("https://apnews.com/article/x", "", 3),
    ("https://www.ft.com/content/x", "", 3), ("https://www.cnbc.com/x", "", 4), ("https://blog.example.com", "", 4),
    ("https://finance.yahoo.com/n", "Reuters", 3), ("https://finance.yahoo.com/n", "Zacks", 4),
    ("https://evil.com/n", "Reuters", 4), ("https://reuters.com.evil.io/x", "", 4), ("javascript:x", "", 4)])
def test_tiers(url, publisher, tier):
    assert tier_of(url, publisher=publisher) == tier


def test_company_investor_pages_are_tier_two():
    assert tier_of("https://investors.duke-energy.com/x", company=web_research.company_hosts("https://www.duke-energy.com")) == 2


# ── staleness ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("form,period,filed,status", [
    ("10-K", "2025-12-31", "2026-02-26", "ok"), ("10-K", "2024-12-31", "2025-02-26", "stale"),
    ("10-Q", "2026-09-30", "2026-11-05", "ok"), ("10-Q", "2026-06-30", "2026-08-04", "stale"),
    ("8-K", "2026-11-17", "2026-11-17", "ok"), ("8-K", "2026-07-17", "2026-07-17", "stale"), ("10-Q", "", "", "ok")])
def test_filing_currency(form, period, filed, status):
    assert screen.filing_status(form, period, {"10-Q": "2026-09-30", "10-K": "2025-12-31"}, filed=filed) == status


@pytest.mark.parametrize("day,limit,status", [("2026-09-01", 90, "ok"), ("2026-08-31", 90, "stale"), ("", 90, "stale"),
                                              ("2026-12-05", 90, "stale"), ("2025-06-01", 548, "ok"), ("2025-05-30", 548, "stale")])
def test_dated_currency(day, limit, status):
    assert screen.dated_status(day, limit) == status


# ── duplicates ───────────────────────────────────────────────────────────────

def ev(i, passage="p", url="https://a.com/1", tier=1, facts=(), status="ok", subject="DUK"):
    return Evidence(i, "k", subject, passage, list(facts), Source(url, "", "", tier), status=status)


def test_same_address_or_same_text_is_a_duplicate():
    known = {"ev_1": ev("ev_1")}
    assert screen.find_duplicate(known, ev("", "other")) == "ev_1"
    assert screen.find_duplicate(known, ev("", " P ", "https://b.com")) == "ev_1"
    assert screen.find_duplicate(known, ev("", "other", "https://b.com")) is None
    assert screen.find_duplicate(known, ev("", "p", subject="SO")) is None


def test_merging_keeps_one_id_and_adds_only_new_text():
    merged, new = screen.merge(ev("ev_1", "a b"), ev("", "c"))
    assert (merged.id, merged.passage, new) == ("ev_1", "a b\nc", "c")
    assert screen.merge(merged, ev("", "a b"))[1] == ""


SETUP = "Need: d\nHypotheses:\nH1 a [status: open]\nH2 b [status: open]\n"


def ask(kind, focus):
    return f"Action: {kind}\nAction Input: subject=DUK; focus={focus}; discriminates=H1,H2\n"


def test_in_a_run_two_passages_from_one_filing_share_one_id(monkeypatch):
    text = "The rate case was settled in May. " + "x" * 600 + ". Coal ash costs were recovered in full."
    record = {"form": "10-K", "filed": "2026-02-26", "accession": "0001-26-1", "cik": "1", "primary_doc": "d.htm",
              "documents_url": "https://www.sec.gov/Archives/edgar/data/1/000126000001/"}
    monkeypatch.setattr(er, "call_tool", lambda n, **k: [dict(record)])
    monkeypatch.setattr(edgar_live, "get_filing_text", lambda *a, **k: text)
    brain = ScriptedBrain(outputs=[SETUP + ask("filing_disclosure", "rate case"), ask("filing_disclosure", "coal ash"),
                                   "Answer: x\nCites:\n"])
    s = run_react_loop("q", brain=brain, user_context={"validated_tickers": ["DUK"]})
    assert list(s.observations) == ["ev_1"] and "rate case" in s.evidence["ev_1"].passage and "Coal ash" in s.evidence["ev_1"].passage
    assert "Coal ash" in brain.prompts[2] and brain.prompts[2].startswith("".join(brain.prompts[1].segments))


def test_in_a_run_stale_evidence_may_strengthen_but_never_eliminate(monkeypatch):
    monkeypatch.setattr(edgar_live, "get_document_text", lambda *a: "The rate case was settled.")
    tools = {"edgar_search_fulltext": [hit(period="2026-06-30")], "sec_filings": LATEST}
    monkeypatch.setattr(er, "call_tool", lambda n, **k: tools[n])
    up = 'Update:\nH2 [{}] obs=ev_1 span="rate case was settled"\n'
    s = run_react_loop("q", brain=ScriptedBrain(outputs=[SETUP + ask("filing_search", "rate case"), up.format("eliminated"),
                       up.format("strengthened") + "Answer: x\nCites: ev_1\n"]), user_context={"validated_tickers": ["DUK"]})
    assert s.evidence_status["ev_1"]["status"] == "stale"
    assert [r["reason"] for r in s.rejections] == ["stale_cannot_eliminate"]
    assert s.hypotheses[1].status == "strengthened"


# ── precedence and contradiction ─────────────────────────────────────────────

def debt(value, period="2026-09-30", unit="USD"):
    return Fact("total_debt", value, unit, period)


@pytest.mark.parametrize("a,b,winner,why", [
    (dict(tier=1, facts=[debt(100)]), dict(tier=4, facts=[debt(150)]), "ev_1", "higher_tier"),
    (dict(tier=3, facts=[debt(100)]), dict(tier=2, facts=[debt(150, "2026-06-30")]), "ev_2", "higher_tier"),
    (dict(tier=1, facts=[debt(100, "2026-06-30")]), dict(tier=1, facts=[debt(150)]), "ev_2", "later_period"),
    (dict(tier=1, facts=[debt(100)]), dict(tier=1, facts=[debt(150)]), None, "unresolved")])
def test_conflicting_figures(a, b, winner, why):
    out = screen.numeric_conflicts({"ev_1": ev("ev_1", "p", "u1", **a), "ev_2": ev("ev_2", "q", "u2", **b)})
    assert [(c["winner"], c["resolved_by"], c["fact"], c["values"]) for c in out] == [(winner, why, "total_debt", [100, 150])]


@pytest.mark.parametrize("x,y", [(debt(100), debt(100.5)), (debt(100, "FY2025-12-31"), debt(150)), (debt(100), debt(150, unit="EUR"))])
def test_agreement_and_incomparable_figures_are_not_conflicts(x, y):
    assert screen.numeric_conflicts({"a": ev("a", facts=[x]), "b": ev("b", facts=[y])}) == []


def test_unavailable_items_never_conflict():
    assert screen.numeric_conflicts({"a": ev("a", facts=[debt(1)]), "b": ev("b", facts=[debt(9)], status="unavailable")}) == []


def test_training_and_exam_runs_do_not_get_the_new_kinds():
    assert er.FIXED_ANSWER_KINDS == {"filing_disclosure", "financial_fundamentals", "material_events", "market_state", "portfolio_context"}


@pytest.mark.parametrize("kind", ["news", "filing_search", "web_research"])
def test_dated_questions_never_see_todays_sources(monkeypatch, kind):
    monkeypatch.setattr(er, "call_tool", lambda *a, **k: pytest.fail("must not fetch"))
    assert er.resolve(req(kind), NS(as_of="2019-06-30")).unavailable.reason == "not_point_in_time"


def test_a_list_of_filing_records_never_becomes_citable_by_merging():
    known = {"ev_1": ev("ev_1")}
    assert screen.find_duplicate(known, ev("", "8-K filed 2026-11-02", status="metadata_only")) is None
    assert screen.find_duplicate({"ev_1": ev("ev_1", status="metadata_only")}, ev("", "other")) is None
    assert screen.find_duplicate(known, ev("", "older text", status="stale")) is None     # nor does stale text become current
