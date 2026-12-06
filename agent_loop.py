import json

from openai import OpenAIError

from agent_config import MAX_TOOL_ROUNDS
from agent_tools import validate_tool_arguments
from conversation import add_token_usage, append_message, build_request_messages


def serialize_assistant_message(assistant_message):
    message = {
        "role": "assistant",
        "content": assistant_message.content,
    }
    if assistant_message.tool_calls:
        message["tool_calls"] = [
            {
                "id": tool_call.id,
                "type": tool_call.type,
                "function": {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                },
            }
            for tool_call in assistant_message.tool_calls
        ]
    return message


def execute_tool_call(tool_call, tool_definitions, tool_handlers):
    tool_name = tool_call.function.name
    try:
        arguments = json.loads(tool_call.function.arguments)
        validate_tool_arguments(tool_definitions, tool_name, arguments)
        result = tool_handlers[tool_name](**arguments)
        return {"ok": True, "result": result}
    except json.JSONDecodeError as exc:
        return {"ok": False, "error": f"工具参数不是有效的 JSON：{exc}"}
    except KeyError:
        return {"ok": False, "error": f"模型请求了未注册的工具：{tool_name}"}
    except (OSError, TypeError, ValueError) as exc:
        return {"ok": False, "error": f"工具参数或执行失败：{exc}"}
    except Exception as exc:
        return {"ok": False, "error": f"工具执行失败：{exc}"}


def run_tool_loop(
    messages,
    prompt,
    request_fn,
    tool_definitions,
    tool_handlers,
    uploaded_file_ids=None,
    max_tool_rounds=MAX_TOOL_ROUNDS,
):
    """Run model/tool exchanges until a final assistant response is returned."""
    uploaded_file_ids = uploaded_file_ids or []
    assistant_message, total_usage, _ = request_fn(
        build_request_messages(messages, uploaded_file_ids, prompt),
        tool_definitions,
    )
    total_usage = dict(total_usage)
    append_message(messages, serialize_assistant_message(assistant_message))
    tool_round = 0
    loop_error = None

    while assistant_message.tool_calls:
        if tool_round >= max_tool_rounds:
            loop_error = f"工具调用超过单轮上限 {max_tool_rounds}，已停止继续执行。"
            print(f"[tool round {tool_round + 1}/{max_tool_rounds}] {loop_error}")
            for tool_call in assistant_message.tool_calls:
                append_message(
                    messages,
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(
                            {"ok": False, "error": loop_error}, ensure_ascii=False
                        ),
                    },
                )
            assistant_message, usage, _ = request_fn(
                build_request_messages(messages, uploaded_file_ids, prompt)
            )
            add_token_usage(total_usage, usage)
            append_message(messages, serialize_assistant_message(assistant_message))
            break

        tool_round += 1
        print(
            f"[tool round {tool_round}/{max_tool_rounds}] "
            f"模型请求调用 {len(assistant_message.tool_calls)} 个工具"
        )
        for tool_call in assistant_message.tool_calls:
            tool_name = tool_call.function.name
            print(f"[tool round {tool_round}] 正在执行 {tool_name}…")
            result = execute_tool_call(tool_call, tool_definitions, tool_handlers)
            print(
                f"[tool round {tool_round}] {tool_name} "
                f"{'完成' if result['ok'] else '失败'}"
            )
            append_message(
                messages,
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result, ensure_ascii=False),
                },
            )

        try:
            assistant_message, usage, _ = request_fn(
                build_request_messages(messages, uploaded_file_ids, prompt),
                tool_definitions,
            )
            add_token_usage(total_usage, usage)
        except OpenAIError as exc:
            loop_error = str(exc)
            print(f"工具结果已记录，但后续 API 请求失败：{exc}")
            break
        append_message(messages, serialize_assistant_message(assistant_message))

    return assistant_message, total_usage, tool_round, loop_error
