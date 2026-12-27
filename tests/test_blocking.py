import json
import shutil

import pytest

from app import tools
from app.tools import LINES, LINES_PATH, block_other_number, block_self


@pytest.fixture(autouse=True)
def temp_lines_file(tmp_path, monkeypatch):
    """Persisting writes the file: point it at a copy so the real data/lines.json is never touched."""
    copy = tmp_path / "lines.json"
    shutil.copy(LINES_PATH, copy)
    monkeypatch.setattr(tools, "LINES_PATH", copy)
    return copy


def stored(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_block_self_blocks_line_in_memory_and_file(temp_lines_file):
    phone = next(iter(LINES))
    assert "blocked" in block_self.invoke({"phone": f" {phone} "})
    assert LINES[phone]["blocked"] is True
    assert stored(temp_lines_file)[phone]["blocked"] is True


def test_block_self_unknown_line(temp_lines_file):
    assert block_self.invoke({"phone": "999"}).startswith("Error")


def test_block_other_number_adds_once(temp_lines_file):
    phone = next(iter(LINES))
    block_other_number.invoke({"phone": phone, "other_number": "01099999999"})
    assert "already blocked" in block_other_number.invoke({"phone": phone, "other_number": "01099999999"})
    assert LINES[phone]["blocked_numbers"] == ["01099999999"]
    assert stored(temp_lines_file)[phone]["blocked_numbers"] == ["01099999999"]


def test_block_other_number_rejects_own_line_and_bad_input(temp_lines_file):
    phone = next(iter(LINES))
    assert "block_self" in block_other_number.invoke({"phone": phone, "other_number": phone})
    assert block_other_number.invoke({"phone": phone, "other_number": "abc"}).startswith("Error")
    assert block_other_number.invoke({"phone": "999", "other_number": "0100"}).startswith("Error")
    assert "blocked_numbers" not in LINES[phone]
