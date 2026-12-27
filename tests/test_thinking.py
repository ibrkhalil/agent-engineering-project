from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent import drop_old_thinking

THINK = {"type": "thinking", "thinking": "", "signature": "abc"}
TEXT = {"type": "text", "text": "hello"}
TOOL_USE = {"type": "tool_use", "id": "t1", "name": "get_line", "input": {}}


def test_thinking_from_earlier_turns_is_dropped():
    old = AIMessage(content=[THINK, TEXT])
    msgs = [HumanMessage("hi"), old, HumanMessage("again")]
    out = drop_old_thinking(msgs)
    assert out[1].content == [TEXT]
    assert old.content == [THINK, TEXT]   # the stored message is not changed


def test_thinking_in_the_current_turn_stays():
    current = AIMessage(content=[THINK, TOOL_USE], tool_calls=[{"name": "get_line", "args": {}, "id": "t1"}])
    msgs = [HumanMessage("hi"), current, ToolMessage("{}", tool_call_id="t1")]
    assert drop_old_thinking(msgs)[1].content == [THINK, TOOL_USE]


def test_text_only_and_string_messages_are_untouched():
    msgs = [HumanMessage("hi"), AIMessage(content="plain"), HumanMessage("again")]
    assert drop_old_thinking(msgs) == msgs
