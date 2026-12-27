from app.agent import APPROVALS, TOOLS


def test_every_blocking_tool_needs_approval_every_time():
    blocking = [t.name for t in TOOLS if t.name.startswith(("block", "unblock"))]
    assert blocking, "no blocking tools registered"
    for name in blocking:
        rule = APPROVALS.get(name)
        assert rule, f"{name} runs without a person approving it"
        assert "when" not in rule, f"{name} only needs approval sometimes"
        assert {"approve", "reject"} <= set(rule["allowed_decisions"])
