"""The test run never writes RAPHI's real data, and state files live where asked."""
import builtins
from pathlib import Path

import pytest

from backend.autonomy_controller import AutonomyController

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("rel", ["eval_runs.jsonl", "data/autonomy/x.json", ".raphi_memory/memory.json",
                                 ".model_cache/X.pkl", "settings.json", "portfolio.json"])
def test_a_write_to_real_data_is_blocked(rel, write_violations):
    before = list(write_violations)
    with pytest.raises(PermissionError, match="must not write real RAPHI data"):
        builtins.open(ROOT / rel, "a")
    assert len(write_violations) == len(before) + 1
    write_violations[:] = before   # this violation was deliberate


def test_reading_real_data_is_still_allowed():
    with open(ROOT / "company_tickers.json") as fh:
        assert fh.read(1)


def test_autonomy_policy_is_saved_next_to_the_requested_file(tmp_path):
    controller = AutonomyController(policy_file=tmp_path / "nested" / "policy.json")
    controller._save()
    assert (tmp_path / "nested" / "policy.json").exists()


def test_first_ticker_of_a_new_user_does_not_fail_for_lack_of_graph_peers(monkeypatch):
    import raphi_server
    monkeypatch.setattr(raphi_server, "_load_settings_for_scope", lambda scope: {"watchlist": []})
    monkeypatch.setattr(raphi_server, "_save_settings_for_scope", lambda s, scope: None)
    out = raphi_server._register_ticker_for_agentic_analysis("NVDA", "unit:new-user")
    assert out["gnn_added"] is False and "at least 2" in out["gnn_error"]
