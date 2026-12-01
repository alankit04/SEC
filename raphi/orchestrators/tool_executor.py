import asyncio
import concurrent.futures
import copy
import os
import threading
from datetime import datetime, timezone

from raphi.orchestrators.state import WorkflowState, ToolPlanStep, ToolTrace
from backend.retrieval_guardrail import screen_retrieval_result
import time


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


_TOOL_TIMEOUT = {
    "sec_filings":        15,
    "edgar_live_summary": 15,
    "stock_detail":       10,
    "stock_news":         10,
    "ml_signal":          30,
    "portfolio_snapshot": 5,
}
_DEFAULT_TIMEOUT = 15


def _firecrawl_fallback(tool_name: str, kwargs: dict) -> dict | list | None:
    """
    Attempt to retrieve data via Firecrawl when the primary source times out.
    Returns result dict/list on success, None if Firecrawl is unavailable or also fails.
    """
    try:
        from backend.firecrawl_client import search_web, is_available
        if not is_available():
            return None

        ticker = kwargs.get("ticker", "")
        now = _now_iso()

        if tool_name in ("sec_filings", "edgar_live_summary"):
            query = f"{ticker} SEC 10-Q 10-K 8-K filing 2026"
            results = search_web(query, limit=5, scrape_results=True, max_chars_per_result=3000)
            hits = [r for r in results if r.get("success") and r.get("markdown")]
            if not hits:
                return None
            return [{
                "ticker":       ticker.upper(),
                "form":         "web-fallback",
                "filed":        now[:10],
                "accession":    "",
                "sec_url":      h.get("url", ""),
                "documents_url": h.get("url", ""),
                "source_type":  "sec",
                "provider":     "Firecrawl fallback",
                "retrieved_at": now,
                "raw_excerpt":  h.get("markdown", "")[:1500],
                "title":        h.get("title", ""),
            } for h in hits[:3]]

        if tool_name == "stock_detail":
            query = f"{ticker} stock price market cap fundamentals today"
            results = search_web(query, limit=3, scrape_results=True, max_chars_per_result=2000)
            hits = [r for r in results if r.get("success") and r.get("markdown")]
            if not hits:
                return None
            return {
                "ticker":       ticker.upper(),
                "source_type":  "market",
                "provider":     "Firecrawl fallback",
                "retrieved_at": now,
                "url":          hits[0].get("url", ""),
                "raw_excerpt":  hits[0].get("markdown", "")[:1500],
                "title":        hits[0].get("title", ""),
            }

        if tool_name == "stock_news":
            query = f"{ticker} stock news today"
            results = search_web(query, limit=5, scrape_results=False, max_chars_per_result=500)
            hits = [r for r in results if r.get("success")]
            if not hits:
                return None
            return {
                "ticker":       ticker.upper(),
                "source_type":  "news",
                "provider":     "Firecrawl fallback",
                "retrieved_at": now,
                "items": [{
                    "title":  h.get("title", ""),
                    "url":    h.get("url", ""),
                    "source": "Firecrawl web search",
                } for h in hits],
            }

    except Exception:
        pass
    return None


# ── reuse of identical evidence (backend/tool_result_cache.py) ───────────────
# Shared, public, slow-changing sources only: never a user's portfolio, never a model
# call, never an error or an empty result. The cache is async, so it lives on one
# background event loop that every thread submits to.
_CACHE_TTL_S = {"stock_detail": 60, "stock_news": 120, "sec_filings": 300,
                "edgar_live_summary": 300, "xbrl_fundamentals": 3600, "price_history": 3600,
                "web_research": 86_400, "edgar_search_fulltext": 600, "debt_and_leverage": 3600}
_cache_lock = threading.Lock()
_cache_loop = None
_cache = None


class _NotReusable(Exception):
    def __init__(self, result):
        self.result = result


def _evidence_cache():
    global _cache_loop, _cache
    with _cache_lock:
        if _cache is None:
            from backend.tool_result_cache import ToolResultCache
            _cache_loop = asyncio.new_event_loop()
            threading.Thread(target=_cache_loop.run_forever, name="evidence-cache", daemon=True).start()
            _cache = ToolResultCache()
        return _cache, _cache_loop


def clear_evidence_cache() -> None:
    cache, loop = _evidence_cache()
    asyncio.run_coroutine_threadsafe(cache.invalidate_all(), loop).result(10)


def _reusable(result) -> bool:
    if not result:
        return False
    items = result if isinstance(result, list) else [result]
    return not any(isinstance(i, dict) and i.get("error") for i in items)


def call_tool(tool_name, **kwargs):
    if tool_name not in _CACHE_TTL_S or os.environ.get("RAPHI_EVIDENCE_CACHE", "1") == "0":
        return _call_tool(tool_name, **kwargs)
    cache, loop = _evidence_cache()

    async def produce():
        result = await asyncio.to_thread(_call_tool, tool_name, **kwargs)
        if not _reusable(result):
            raise _NotReusable(result)
        return result

    try:
        value, _ = asyncio.run_coroutine_threadsafe(cache.get_or_compute(
            tool_name=tool_name, arguments=kwargs, source="evidence", producer=produce,
            ttl_s=_CACHE_TTL_S[tool_name]), loop).result()
    except _NotReusable as exc:
        return exc.result
    return copy.deepcopy(value)


def _call_tool(tool_name, **kwargs):
    """Runs the tool in this process, from the library the MCP server also serves."""
    try:
        from backend.raphi_mcp_server import call_in_process
        return call_in_process(tool_name, **kwargs)
    except Exception as e:
        return {"error": f"Tool {tool_name} unavailable: {e}"}


def execute_plan(state: WorkflowState) -> WorkflowState:
    for step in state.tool_plan:
        # Skip steps that already have a successful result from a previous attempt
        existing = state.retrieval_results.get(step.id)
        if existing is not None and not (isinstance(existing, dict) and existing.get("error")):
            continue

        start = time.time()
        ok = True
        error = None
        result = None
        timeout = _TOOL_TIMEOUT.get(step.tool_name, _DEFAULT_TIMEOUT)

        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = pool.submit(call_tool, step.tool_name, **step.args)
        try:
            result = future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            pool.shutdown(wait=False)
            if step.required:
                # Primary source timed out — try Firecrawl before giving up
                fallback = _firecrawl_fallback(step.tool_name, step.args)
                if fallback:
                    result = fallback
                    error = None
                else:
                    # Firecrawl also failed — tell user clearly
                    ticker = step.args.get("ticker", "")
                    state.final_answer = (
                        f"Could not retrieve {step.tool_name}"
                        f"{f' for {ticker}' if ticker else ''} — "
                        f"primary source timed out after {timeout}s and the "
                        f"web fallback also returned no data. Please try again."
                    )
                    state.add_error({"tool": step.tool_name, "error": f"timed out after {timeout}s, fallback failed"})
                    return state
            else:
                # Optional tool — skip silently
                result = {"error": f"Tool {step.tool_name} timed out after {timeout}s (optional, skipped)"}
                ok = False
                error = result["error"]
        else:
            pool.shutdown(wait=False)

        if result is None:
            result = {"error": f"Tool {step.tool_name} returned no data"}

        if isinstance(result, dict) and result.get("error") and error is None:
            ok = False
            error = result["error"]

        end = time.time()
        # Control Plane 3 — retrieval gate. Screen external tool output for
        # prompt-injection payloads before it is trusted as context.
        result = screen_retrieval_result(step.tool_name, result)
        state.retrieval_results[step.id] = result
        state.add_trace(ToolTrace(
            tool_name=step.tool_name,
            args=step.args,
            started_at=datetime.fromtimestamp(start, tz=timezone.utc).isoformat(),
            ended_at=datetime.fromtimestamp(end, tz=timezone.utc).isoformat(),
            latency_ms=int((end - start) * 1000),
            ok=ok,
            error=error,
            output_summary=str(result)[:500],
            status="success" if ok else "failed",
        ))
        if not ok and step.required:
            state.add_error({"tool": step.tool_name, "error": error})

    return state
