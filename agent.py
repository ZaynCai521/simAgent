import shlex

from agent_config import MESSAGE_CAPACITY
from agent_loop import run_tool_loop, serialize_assistant_message
from agent_tools import register_default_tools
from conversation import print_summary_result, summarize_old_messages
from deepseek_client import (
    OpenAIError,
    request_chat_completion,
    upload_file,
)
from event_logger import write_jsonl_event


def run_agent():
    tool_definitions, tool_handlers = register_default_tools()
    messages = []
    uploaded_file_ids = []
    turn_number = 0
    write_jsonl_event("session_start", capacity=MESSAGE_CAPACITY)

    while True:
        prompt = input("prompt: ")
        if prompt == "exit":
            break

        if prompt == "/unload":
            uploaded_file_ids.clear()
            print("已从后续请求中移除文件引用；远端文件仍保留在 DeepSeek Files 中。")
            continue

        if prompt == "/upload" or prompt.startswith("/upload "):
            try:
                command = shlex.split(prompt)
                if len(command) != 2:
                    raise ValueError("用法：/upload <文件路径>")
                if len(uploaded_file_ids) >= 20:
                    raise ValueError("单次请求最多引用 20 个文件。")
                uploaded = upload_file(command[1])
                uploaded_file_ids.append(uploaded.id)
                print(f"文件已上传并加入对话：{uploaded.filename} ({uploaded.id})")
            except (OSError, ValueError) as exc:
                print(f"文件上传失败：{exc}")
            except Exception as exc:
                print(f"文件上传失败：{exc}")
            continue

        turn_number += 1
        if len(messages) + 1 >= MESSAGE_CAPACITY:
            try:
                summary_result, summary_error = summarize_old_messages(
                    messages, request_chat_completion, write_jsonl_event
                )
            except (OpenAIError, RuntimeError) as exc:
                summary_result, summary_error = None, str(exc)
            print_summary_result(summary_result, summary_error)
            if summary_error:
                print("本条消息尚未发送；请稍后重试。原有消息队列已保留。")
                print(
                    f"[tokens] input=not_sent, output=not_sent, "
                    f"messages={len(messages)}/{MESSAGE_CAPACITY}"
                )
                write_jsonl_event(
                    "turn_error",
                    turn=turn_number,
                    prompt=prompt,
                    error=summary_error,
                    messages=messages,
                )
                continue

        messages.append({"role": "user", "content": prompt})
        try:
            (
                assistant_message,
                total_token_usage,
                tool_round,
                tool_loop_error,
            ) = run_tool_loop(
                messages=messages,
                prompt=prompt,
                request_fn=request_chat_completion,
                tool_definitions=tool_definitions,
                tool_handlers=tool_handlers,
                uploaded_file_ids=uploaded_file_ids,
            )
        except OpenAIError as exc:
            print(f"API 请求失败：{exc}")
            print(
                f"[tokens] input=unknown, output=unknown, "
                f"messages={len(messages)}/{MESSAGE_CAPACITY}"
            )
            write_jsonl_event(
                "turn_error",
                turn=turn_number,
                prompt=prompt,
                error=str(exc),
                messages=messages,
            )
            continue

        if assistant_message.content:
            print(assistant_message.content)

        if len(messages) >= MESSAGE_CAPACITY:
            try:
                summary_result, summary_error = summarize_old_messages(
                    messages, request_chat_completion, write_jsonl_event
                )
            except (OpenAIError, RuntimeError) as exc:
                summary_result, summary_error = None, str(exc)
            print_summary_result(summary_result, summary_error)

        input_tokens = total_token_usage["input"]
        output_tokens = total_token_usage["output"]
        print(
            "[tokens] "
            f"input={input_tokens if input_tokens is not None else 'unknown'}, "
            f"output={output_tokens if output_tokens is not None else 'unknown'}, "
            f"messages={len(messages)}/{MESSAGE_CAPACITY}"
        )
        write_jsonl_event(
            "turn",
            turn=turn_number,
            prompt=prompt,
            assistant_message=serialize_assistant_message(assistant_message),
            token_usage=total_token_usage,
            tool_rounds=tool_round,
            tool_loop_error=tool_loop_error,
            messages=messages,
        )


if __name__ == "__main__":
    run_agent()
