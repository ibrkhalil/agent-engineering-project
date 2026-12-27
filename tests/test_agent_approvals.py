from types import SimpleNamespace

from app.agent import has_fee, mask_mobile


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


def test_mask_mobile_redacts_phone_number_in_traced_data():
    data = {"messages": [{"content": "My number is 01000000002, what plan am I on?"}]}

    masked = mask_mobile(data)

    assert "01000000002" not in masked["messages"][0]["content"]
    assert "[REDACTED_PHONE]" in masked["messages"][0]["content"]


def test_mask_mobile_leaves_non_phone_numbers_alone():
    data = {"text": "The Max plan has a 100 GB fair-use limit for 500 EGP."}

    masked = mask_mobile(data)

    assert masked == data
