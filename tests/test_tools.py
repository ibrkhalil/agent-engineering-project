import json

from app.tools import LINES, LINES_PATH, change_plan, get_line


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
