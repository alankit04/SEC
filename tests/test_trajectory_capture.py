from raphi.orchestrators.state import WorkflowState, ReasonStep, EvidenceRequest
from raphi.orchestrators.trajectory import serialize_trajectory
from backend.eval_logger import build_run_record


def test_serialize_trajectory_shapes_steps():
    st = WorkflowState(run_id="r", user_query="q", intent="agentic",
                       risk_class="medium", entities=[], tickers=[])
    st.brain_descriptor = "scripted/test"
    st.transcript = [
        ReasonStep(kind="setup", raw_text="Need: x", need="x"),
        ReasonStep(kind="action", raw_text="...", action=EvidenceRequest(
            kind="market_state", subject="AAPL", focus="m", discriminates=["H1"])),
        ReasonStep(kind="answer", raw_text="Answer: done", answer="done", citations=["ev_1"]),
    ]
    traj = serialize_trajectory(st)
    assert [s["kind"] for s in traj] == ["setup", "action", "answer"]
    assert traj[1]["action"]["kind"] == "market_state"
    assert traj[2]["citations"] == ["ev_1"]


def test_run_record_includes_trajectory_and_descriptor():
    rec = build_run_record(prompt="q", final_response="a",
                           trajectory=[{"kind": "answer"}], brain_descriptor="scripted/test")
    assert rec["trajectory"] == [{"kind": "answer"}]
    assert rec["brain_descriptor"] == "scripted/test"
