import json

from app.tools import LINES_PATH, get_line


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
