from types import SimpleNamespace

from app.agent import has_fee


def _request(fee_egp):
    return SimpleNamespace(tool_call={"args": {"fee_egp": fee_egp}})


def test_no_fee_does_not_need_approval():
    assert has_fee(_request(0)) is False


def test_positive_fee_needs_approval():
    assert has_fee(_request(200)) is True


def test_missing_fee_defaults_to_no_approval():
    assert has_fee(SimpleNamespace(tool_call={"args": {}})) is False


def test_unreadable_fee_fails_safe_to_needing_approval():
    assert has_fee(_request("not-a-number")) is True
