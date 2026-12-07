"""serve.py brings the request shapes different harnesses send to the one shape the codec renders."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve


def test_content_parts_roles_and_object_results_become_plain_messages():
    msgs = serve.normalize_messages([
        {"role": "developer", "content": [{"type": "text", "text": "Be brief."}]},
        {"role": "system", "content": ""},
        {"role": "user", "content": [{"type": "text", "text": "What's the weather"}, {"type": "image_url", "image_url": {"url": "x"}},
                                     {"type": "text", "text": "in Lisbon?"}]},
        {"role": "assistant", "content": "", "function_call": {"name": "get_weather", "arguments": "{\"city\": \"Lisbon\"}"}},
        {"role": "function", "name": "get_weather", "content": {"temp_c": 19}},
        {"role": "assistant", "content": "19 degrees."},
        {"role": "user", "content": "thanks"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": {"x": 1}}}]},
        {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "ok"}]},
    ])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant", "user", "assistant", "tool"]
    assert msgs[0]["content"] == "Be brief." and msgs[1]["content"] == "What's the weather\nin Lisbon?"
    assert msgs[2]["content"] is None and msgs[2]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert json.loads(msgs[3]["content"]) == {"temp_c": 19} and msgs[7]["content"] == "ok"
    # and the codec renders every one of them
    codec = serve._codec()
    assert len(codec.prompt(msgs, None)) > 20


def test_tools_from_openai_legacy_functions_and_input_schema():
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    want = [{"type": "function", "function": {"name": "get_weather", "description": "Weather.", "parameters": schema}}]
    assert serve.normalize_tools_field({"tools": want}) == want
    assert serve.normalize_tools_field({"functions": [{"name": "get_weather", "description": "Weather.", "parameters": schema}]}) == want
    assert serve.normalize_tools_field({"tools": [{"name": "get_weather", "description": "Weather.", "input_schema": schema}]}) == want
    assert serve.normalize_tools_field({"tools": [{"type": "web_search_preview"}]}) is None
    assert serve.normalize_tools_field({}) is None


def test_sampling_only_for_a_direct_reply_to_the_user():
    codec = serve._codec()
    user = [{"role": "user", "content": "hi"}]
    assert serve._sampling(codec, user, 0.0, 0.9) is None
    assert serve._sampling(codec, user + [{"role": "assistant", "content": None, "tool_calls": []}, {"role": "tool", "content": "x"}], 0.7, 0.9) is None
    s = serve._sampling(codec, user, 0.7, 0.9)
    assert s[1:3] == (0.7, 0.9) and s[3] is not None
