from raphi.orchestrators.transcript_parser import parse_step


def test_parse_setup_step():
    text = ("Need: decide if AAPL supply chain risk is material\n"
            "Hypotheses:\n"
            "H1 concentrated single-source exposure [status: open]\n"
            "H2 diversified and immaterial [status: open]\n")
    step = parse_step(text)
    assert step.need.startswith("decide if AAPL")
    assert [h.id for h in step.hypotheses] == ["H1", "H2"]
    assert step.hypotheses[0].status == "open"


def test_parse_action_step_with_input():
    text = ("Thought: which evidence separates H1 and H2?\n"
            "Action: filing_disclosure\n"
            "Action Input: subject=AAPL; focus=supplier concentration; discriminates=H1,H2\n")
    step = parse_step(text)
    assert step.action.kind == "filing_disclosure"
    assert step.action.subject == "AAPL"
    assert step.action.focus == "supplier concentration"
    assert step.action.discriminates == ["H1", "H2"]


def test_parse_update_block():
    text = ('Update:\n'
            'H2 [eliminated] obs=ev_3 span="suppliers are single-source"\n'
            'Action: market_state\n'
            'Action Input: subject=AAPL; focus=multiples; discriminates=H1\n')
    step = parse_step(text)
    assert step.updates == [{
        "hyp_id": "H2", "new_status": "eliminated",
        "observation_id": "ev_3", "span": "suppliers are single-source",
    }]


def test_parse_answer_step():
    text = 'Answer: Material but disclosed and partially mitigated.\nCites: ev_3, ev_7\n'
    step = parse_step(text)
    assert step.kind == "answer"
    assert step.answer.startswith("Material but disclosed")
    assert step.citations == ["ev_3", "ev_7"]
