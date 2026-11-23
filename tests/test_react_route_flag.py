import backend.raphi_server as server


def test_select_agentic_runner_honors_flag(monkeypatch):
    monkeypatch.setenv("RAPHI_REACT_LOOP", "1")
    runner = server._select_agentic_runner()
    assert runner.__name__ == "run_react_loop"


def test_select_agentic_runner_defaults_to_react(monkeypatch):
    monkeypatch.delenv("RAPHI_REACT_LOOP", raising=False)
    runner = server._select_agentic_runner()
    assert runner.__name__ == "run_react_loop"
    for legacy_value in ("0", "false"):
        monkeypatch.setenv("RAPHI_REACT_LOOP", legacy_value)
        runner = server._select_agentic_runner()
        assert runner.__name__ == "run_agentic_query"
