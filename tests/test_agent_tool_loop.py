import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from agent_config import MAX_TOOL_ROUNDS
from agent_loop import run_tool_loop
from agent_tools import register_default_tools


def make_tool_call(call_id, name, arguments):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def make_assistant(content=None, tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls)


class FakeModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, messages, tool_definitions=None):
        self.requests.append({
            "messages": deepcopy(messages),
            "tool_definitions": tool_definitions,
        })
        if not self.responses:
            raise AssertionError("FakeModel ran out of configured responses")
        return self.responses.pop(0), {"input": 3, "output": 2}, "stop"


def run_turn(fake_model, messages=None, tool_definitions=None, tool_handlers=None):
    if tool_definitions is None or tool_handlers is None:
        tool_definitions, tool_handlers = register_default_tools()
    messages = messages or [{"role": "user", "content": "run tool"}]
    result = run_tool_loop(
        messages=messages,
        prompt="run tool",
        request_fn=fake_model,
        tool_definitions=tool_definitions,
        tool_handlers=tool_handlers,
    )
    return result, messages


def get_tool_messages(messages):
    return [message for message in messages if message.get("role") == "tool"]


def test_no_tool_call_returns_assistant_text_after_one_model_request():
    fake_model = FakeModel([make_assistant("done")])

    (assistant, usage, rounds, error), messages = run_turn(fake_model)

    assert assistant.content == "done"
    assert usage == {"input": 3, "output": 2}
    assert rounds == 0
    assert error is None
    assert len(fake_model.requests) == 1
    assert [message["role"] for message in messages] == ["user", "assistant"]


def test_tool_result_is_correlated_by_tool_call_id_then_model_finishes():
    fake_model = FakeModel([
        make_assistant(tool_calls=[make_tool_call("call-1", "list_files", "{}")]),
        make_assistant("directory listed"),
    ])

    (assistant, usage, rounds, error), messages = run_turn(fake_model)

    tool_messages = get_tool_messages(messages)
    assert assistant.content == "directory listed"
    assert [message["tool_call_id"] for message in tool_messages] == ["call-1"]
    assert json.loads(tool_messages[0]["content"])["ok"] is True
    assert fake_model.requests[1]["messages"][-1]["tool_call_id"] == "call-1"
    assert rounds == 1
    assert error is None
    assert usage == {"input": 6, "output": 4}


@pytest.mark.parametrize(
    ("tool_name", "arguments", "expected_error"),
    [
        ("read_file", "{", "不是有效的 JSON"),
        ("read_file", "[]", "必须是 JSON 对象"),
        ("write_file", '{"filename":"unused.txt"}', "缺少必填参数"),
        ("read_file", '{"path":"agent.py","extra":1}', "未定义参数"),
        ("read_file", '{"path":123}', "类型错误"),
    ],
)
def test_invalid_tool_arguments_are_returned_to_model_without_crashing(
    tool_name, arguments, expected_error
):
    fake_model = FakeModel([
        make_assistant(tool_calls=[make_tool_call("bad-call", tool_name, arguments)]),
        make_assistant("handled invalid arguments"),
    ])

    (assistant, _usage, rounds, error), messages = run_turn(fake_model)

    tool_messages = get_tool_messages(messages)
    result = json.loads(tool_messages[0]["content"])
    assert assistant.content == "handled invalid arguments"
    assert tool_messages[0]["tool_call_id"] == "bad-call"
    assert result["ok"] is False
    assert expected_error in result["error"]
    assert rounds == 1
    assert error is None
    assert len(fake_model.requests) == 2


def test_tool_failure_is_returned_to_model_then_loop_finishes():
    fake_model = FakeModel([
        make_assistant(tool_calls=[
            make_tool_call(
                "missing-file-call",
                "read_file",
                '{"path":"tests/no_such_fixture.txt"}',
            )
        ]),
        make_assistant("reported missing file"),
    ])

    (assistant, _usage, rounds, error), messages = run_turn(fake_model)

    tool_messages = get_tool_messages(messages)
    result = json.loads(tool_messages[0]["content"])
    assert assistant.content == "reported missing file"
    assert tool_messages[0]["tool_call_id"] == "missing-file-call"
    assert result["ok"] is False
    assert "找不到文件" in result["error"]
    assert rounds == 1
    assert error is None
    assert len(fake_model.requests) == 2


def test_tool_runtime_error_is_returned_to_model_then_loop_finishes():
    def fail_with_runtime_error():
        raise RuntimeError("simulated failure")

    definitions = [{
        "type": "function",
        "function": {
            "name": "fail_tool",
            "description": "test tool that raises an exception",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    }]
    fake_model = FakeModel([
        make_assistant(tool_calls=[
            make_tool_call("runtime-error-call", "fail_tool", "{}")
        ]),
        make_assistant("reported tool error"),
    ])

    (assistant, _usage, rounds, error), messages = run_turn(
        fake_model,
        tool_definitions=definitions,
        tool_handlers={"fail_tool": fail_with_runtime_error},
    )

    tool_message = get_tool_messages(messages)[0]
    result = json.loads(tool_message["content"])
    returned_tool_message = get_tool_messages(fake_model.requests[1]["messages"])[0]
    assert assistant.content == "reported tool error"
    assert tool_message["tool_call_id"] == "runtime-error-call"
    assert result["ok"] is False
    assert "simulated failure" in result["error"]
    assert returned_tool_message == tool_message
    assert rounds == 1
    assert error is None
    assert len(fake_model.requests) == 2


def test_tool_returning_failure_result_is_passed_to_model_then_loop_finishes():
    def return_failure_result():
        return {"ok": False, "error": "simulated failure"}

    definitions = [{
        "type": "function",
        "function": {
            "name": "failure_result_tool",
            "description": "test tool that returns a failure-shaped result",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    }]
    fake_model = FakeModel([
        make_assistant(tool_calls=[
            make_tool_call("failure-result-call", "failure_result_tool", "{}")
        ]),
        make_assistant("reported returned failure result"),
    ])

    (assistant, _usage, rounds, error), messages = run_turn(
        fake_model,
        tool_definitions=definitions,
        tool_handlers={"failure_result_tool": return_failure_result},
    )

    tool_message = get_tool_messages(messages)[0]
    result = json.loads(tool_message["content"])
    returned_tool_message = get_tool_messages(fake_model.requests[1]["messages"])[0]
    assert assistant.content == "reported returned failure result"
    assert tool_message["tool_call_id"] == "failure-result-call"
    assert result == {
        "ok": True,
        "result": {"ok": False, "error": "simulated failure"},
    }
    assert returned_tool_message == tool_message
    assert rounds == 1
    assert error is None
    assert len(fake_model.requests) == 2


@pytest.mark.parametrize("path", [".env", ".env.local", "files/.env.local"])
def test_read_file_rejects_env_configuration_files(path):
    _definitions, handlers = register_default_tools()

    with pytest.raises(PermissionError, match="不允许读取 .env"):
        handlers["read_file"](path)


def test_multiple_tools_in_one_model_response_are_all_executed():
    fake_model = FakeModel([
        make_assistant(tool_calls=[
            make_tool_call("list-call", "list_files", "{}"),
            make_tool_call("info-call", "get_file_info", '{"path":"agent.py"}'),
        ]),
        make_assistant("both tools completed"),
    ])

    (assistant, _usage, rounds, error), messages = run_turn(fake_model)

    tool_messages = get_tool_messages(messages)
    assert assistant.content == "both tools completed"
    assert {message["tool_call_id"] for message in tool_messages} == {
        "list-call", "info-call"
    }
    assert all(json.loads(message["content"])["ok"] for message in tool_messages)
    assert rounds == 1
    assert error is None


def test_repeated_tool_calls_stop_at_round_limit_and_request_final_text():
    executions = []

    def ping():
        executions.append("ping")
        return "pong"

    definitions = [{
        "type": "function",
        "function": {
            "name": "ping",
            "description": "test tool",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    }]
    responses = [
        make_assistant(tool_calls=[
            make_tool_call(f"call-{index}", "ping", "{}")
        ])
        for index in range(1, MAX_TOOL_ROUNDS + 2)
    ]
    responses.append(make_assistant("stopped at limit"))
    fake_model = FakeModel(responses)

    (assistant, _usage, rounds, error), messages = run_turn(
        fake_model,
        tool_definitions=definitions,
        tool_handlers={"ping": ping},
    )

    tool_messages = get_tool_messages(messages)
    assert assistant.content == "stopped at limit"
    assert rounds == MAX_TOOL_ROUNDS
    assert len(executions) == MAX_TOOL_ROUNDS
    assert len(fake_model.requests) == MAX_TOOL_ROUNDS + 2
    assert fake_model.requests[-1]["tool_definitions"] is None
    assert tool_messages[-1]["tool_call_id"] == f"call-{MAX_TOOL_ROUNDS + 1}"
    assert json.loads(tool_messages[-1]["content"])["ok"] is False
    assert "超过单轮上限" in json.loads(tool_messages[-1]["content"])["error"]
    assert error is not None
