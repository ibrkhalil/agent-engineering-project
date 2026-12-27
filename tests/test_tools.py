import json
import shutil

import pytest

from app import tools
from app.tools import LINES, LINES_PATH, block_self, change_plan, get_line, unblock_line


@pytest.fixture(autouse=True)
def temp_lines_file(tmp_path, monkeypatch):
    """Persisting writes the file: point it at a copy so the real data/lines.json is never touched."""
    copy = tmp_path / "lines.json"
    shutil.copy(LINES_PATH, copy)
    monkeypatch.setattr(tools, "LINES_PATH", copy)
    return copy


def test_get_line_returns_known_fields():
    lines = json.loads(LINES_PATH.read_text(encoding="utf-8"))
    phone, expected = next(iter(lines.items()))

    result = json.loads(get_line.invoke({"phone": phone}))

    assert result == expected
    assert set(result) == {"name", "plan", "months_in_contract", "roaming", "outage_reported"}


def test_get_line_unknown_phone_returns_error():
    result = get_line.invoke({"phone": "00000000000"})

    assert result.startswith("Error:")
    assert "00000000000" in result


def test_get_line_trims_whitespace():
    lines = json.loads(LINES_PATH.read_text(encoding="utf-8"))
    phone, expected = next(iter(lines.items()))

    result = json.loads(get_line.invoke({"phone": f"  {phone}  "}))

    assert result == expected


def test_change_plan_with_no_fee_applies_immediately():
    phone, line = next(iter(LINES.items()))

    result = change_plan.invoke({"phone": phone, "new_plan": "Max", "fee_egp": 0})

    assert "No fee applies" in result
    assert line["plan"] == "Max"
    assert json.loads(get_line.invoke({"phone": phone}))["plan"] == "Max"


def test_change_plan_with_fee_still_applies_and_reports_it():
    # The approval gate runs in app/agent.py before this tool is called; the tool itself
    # just records the change the model already got approval for.
    phone, line = next(iter(LINES.items()))

    result = change_plan.invoke({"phone": phone, "new_plan": "Basic", "fee_egp": 200})

    assert "200" in result
    assert "fee" in result.lower()
    assert line["plan"] == "Basic"


def test_change_plan_unknown_phone_returns_error():
    result = change_plan.invoke({"phone": "00000000000", "new_plan": "Max", "fee_egp": 0})

    assert result.startswith("Error:")


def test_change_plan_rejects_invalid_plan_name():
    phone = next(iter(LINES))

    result = change_plan.invoke({"phone": phone, "new_plan": "Ultra", "fee_egp": 0})

    assert result.startswith("Error:")
    assert LINES[phone]["plan"] != "Ultra"


def test_change_plan_rejects_negative_fee():
    phone = next(iter(LINES))
    original_plan = LINES[phone]["plan"]

    result = change_plan.invoke({"phone": phone, "new_plan": "Max", "fee_egp": -50})

    assert result.startswith("Error:")
    assert LINES[phone]["plan"] == original_plan


def test_unblock_line_unblocks_blocked_line(temp_lines_file):
    phone = "01000000004"
    assert LINES[phone]["blocked"] is True

    result = unblock_line.invoke({"phone": phone, "reason": "Found lost phone"})

    assert f"Line {phone} has been unblocked." in result
    assert "Found lost phone" in result
    assert LINES[phone]["blocked"] is False
    assert json.loads(temp_lines_file.read_text(encoding="utf-8"))[phone]["blocked"] is False
    assert LINES[phone]["unblock_history"] == [{"reason": "Found lost phone"}]
    assert json.loads(get_line.invoke({"phone": phone}))["blocked"] is False


def test_unblock_line_trims_phone_and_reason():
    phone = "01000000004"

    result = unblock_line.invoke({"phone": f"  {phone}  ", "reason": "  Recovered device  "})

    assert f"Line {phone} has been unblocked." in result
    assert "Recovered device" in result
    assert LINES[phone]["blocked"] is False
    assert LINES[phone]["unblock_history"] == [{"reason": "Recovered device"}]


def test_unblock_line_rejects_non_blocked_line():
    phone = "01000000001"
    before = dict(LINES[phone])

    result = unblock_line.invoke({"phone": phone, "reason": "Customer requested unblock"})

    assert result.startswith("Error:")
    assert "not currently blocked" in result
    assert LINES[phone] == before


def test_unblock_line_unknown_phone_returns_error():
    result = unblock_line.invoke({"phone": "00000000000", "reason": "Found phone"})

    assert result.startswith("Error:")
    assert "00000000000" in result


def test_unblock_line_rejects_empty_reason():
    phone = "01000000004"

    result = unblock_line.invoke({"phone": phone, "reason": "   "})

    assert result.startswith("Error:")
    assert LINES[phone]["blocked"] is True
    assert "unblock_history" not in LINES[phone]


def test_block_then_unblock_roundtrip(temp_lines_file):
    phone = "01000000002"

    block_result = block_self.invoke({"phone": phone})
    assert "blocked" in block_result.lower()
    assert LINES[phone]["blocked"] is True
    assert json.loads(temp_lines_file.read_text(encoding="utf-8"))[phone]["blocked"] is True

    unblock_result = unblock_line.invoke({"phone": phone, "reason": "Identity verified"})
    assert "unblocked" in unblock_result.lower()
    assert LINES[phone]["blocked"] is False
    assert json.loads(temp_lines_file.read_text(encoding="utf-8"))[phone]["blocked"] is False
    assert LINES[phone]["unblock_history"] == [{"reason": "Identity verified"}]
