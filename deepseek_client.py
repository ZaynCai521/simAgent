import os
from pathlib import Path

from openai import OpenAI, OpenAIError

from agent_config import DEEPSEEK_BASE_URL, DEEPSEEK_MODEL


def create_client():
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("请先设置环境变量 DEEPSEEK_API_KEY")
    return OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL)


def upload_file(file_path):
    path = Path(file_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"找不到文件：{path}")
    if path.suffix.lower() == ".pdf":
        raise ValueError("user_data 不支持 PDF；PDF 需要 text_recognition purpose。")
    if path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError("user_data 文件不能超过 32 MiB。")

    client = create_client()
    with path.open("rb") as file_obj:
        uploaded = client.files.create(file=file_obj, purpose="user_data")
    return uploaded


def create_uploaded_files_message(file_ids, prompt):
    content = [{"type": "file", "file_id": file_id} for file_id in file_ids]
    content.append({"type": "text", "text": prompt})
    return {"role": "user", "content": content}


def request_chat_completion(messages, tool_definitions=None, max_tokens=None):
    client = create_client()
    request = {
        "model": DEEPSEEK_MODEL,
        "messages": messages,
        "extra_body": {"thinking": {"type": "disabled"}},
    }
    if tool_definitions:
        request["tools"] = tool_definitions
        request["tool_choice"] = "auto"
    if max_tokens is not None:
        request["max_tokens"] = max_tokens
    response = client.chat.completions.create(**request)

    assistant_message = response.choices[0].message
    usage = response.usage
    token_usage = {
        "input": getattr(usage, "prompt_tokens", None),
        "output": getattr(usage, "completion_tokens", None),
    }
    finish_reason = response.choices[0].finish_reason
    return assistant_message, token_usage, finish_reason
