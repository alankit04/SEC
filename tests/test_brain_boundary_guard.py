import importlib, sys
import raphi.orchestrators.react_loop  # noqa: F401  (import the loop package surface)

LOOP_MODULES = [
    "raphi.orchestrators.react_loop",
    "raphi.orchestrators.prompt_assembler",
    "raphi.orchestrators.transcript_parser",
    "raphi.orchestrators.grounding",
    "raphi.orchestrators.evidence_resolver",
    "raphi.orchestrators.cp4_tool_gate",
    "raphi.brain.factory",
    "raphi.brain.qwen",
]


def test_loop_modules_do_not_import_anthropic():
    # Reload the loop modules in isolation and assert none pulls anthropic in.
    for m in list(sys.modules):
        if m == "anthropic" or m.startswith("anthropic."):
            del sys.modules[m]
    for name in LOOP_MODULES:
        importlib.reload(importlib.import_module(name))
    assert "anthropic" not in sys.modules, "a loop module imported anthropic (boundary leak)"
