import os
import json
import shlex
from pathlib import Path
from openai import OpenAI, OpenAIError

"""
user input
agent loop
    llm
    tool call?
        yes
            tool execution
            return result -> llm
        no
            return
"""


tool_definitions = []
tool_handlers = {}
MAX_MESSAGES = 100


def append_message(messages, message, max_messages=MAX_MESSAGES):
    messages.append(message)
    if len(messages) > max_messages:
        del messages[:-max_messages]


def create_client():
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("请先设置环境变量 DEEPSEEK_API_KEY")
    return OpenAI(api_key=api_key, base_url="https://api.deepseek.com")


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
        # 上传成功后，DeepSeek 会在返回对象中提供该文件的 ID。
        uploaded = client.files.create(file=file_obj, purpose="user_data")
    return uploaded


def create_uploaded_files_message(file_ids):
    if not file_ids:
        return None
    content = [
        {"type": "file", "file_id": file_id}
        for file_id in file_ids
    ]
    content.append(
        {"type": "text", "text": "请将附件作为本对话可供查询的参考资料。"}
    )
    return {"role": "user", "content": content}


class Tool:
    def __init__(self, name, description, properties, required):
        self.name = name
        self.description = description
        self.properties = properties
        self.required = required
        self._validate()

    def _validate(self):
        if not isinstance(self.name, str):
            raise TypeError("name must be a string.")
        if not self.name.strip():
            raise ValueError("name must not be empty.")
        if not isinstance(self.description, str):
            raise TypeError("description must be a string.")
        if not self.description.strip():
            raise ValueError("description must not be empty.")
        if not isinstance(self.properties, dict):
            raise TypeError("properties must be a dictionary.")
        if not isinstance(self.required, list):
            raise TypeError("required must be a list.")
        if not all(isinstance(field, str) for field in self.required):
            raise TypeError("every item in required must be a string.")
        unknown_fields = set(self.required) - self.properties.keys()
        if unknown_fields:
            raise ValueError(
                f"required fields must exist in properties: {sorted(unknown_fields)}"
            )


def register_tool(tool_obj, func):
    if not isinstance(tool_obj, Tool):
        raise TypeError("tool_obj must be a Tool instance.")
    if not callable(func):
        raise TypeError("func must be callable.")
    if tool_obj.name in tool_handlers:
        raise ValueError(f"tool is already registered: {tool_obj.name}")
    tool = {
        "type": "function",
        "function": {
            "name": tool_obj.name,
            "description": tool_obj.description,
            "parameters": {
                "type": "object",
                "properties": tool_obj.properties,
                "required": tool_obj.required,
            },
        },
    }
    tool_definitions.append(tool)
    tool_handlers[tool_obj.name] = func


def request_chat_completion(messages, tool_definitions=None):
    client = create_client()

    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=messages,
        tools=tool_definitions,
        tool_choice="auto",
        extra_body={"thinking": {"type": "disabled"}},
    )

    assistant_message = response.choices[0].message
    usage = response.usage
    token_usage = {
        "input": getattr(usage, "prompt_tokens", None),
        "output": getattr(usage, "completion_tokens", None),
    }
    return assistant_message, token_usage


def create_file(filename, content):
    try:
        with open(filename, mode="x", encoding="utf-8") as f:
            f.write(content)
    except FileExistsError as exc:
        raise FileExistsError(f"文件已存在：{filename}") from exc
    return f"文件已创建：{filename}"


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


def register_default_tools():
    create_file_obj = Tool(
        "create_file",
        "Create a file in the current directory",
        {
            "filename": {"type": "string", "description": "Name of the file"},
            "content": {"type": "string", "description": "Content of the file"},
        },
        ["filename", "content"],
    )

    register_tool(create_file_obj, create_file)


def run_agent():
    register_default_tools()
    messages = []
    uploaded_file_ids = []
    history_limit = MAX_MESSAGES

    while True:
        prompt = input("prompt: ")
        if prompt == "exit":
            break

        if prompt == "/unload":
            uploaded_file_ids.clear()
            history_limit = MAX_MESSAGES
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
                # 保存服务端返回的文件 ID，后续请求用它引用文件。
                uploaded_file_ids.append(uploaded.id)
                history_limit = MAX_MESSAGES - 1
                if len(messages) > history_limit:
                    del messages[:-history_limit]
                print(f"文件已上传并加入对话：{uploaded.filename} ({uploaded.id})")
            except (OSError, ValueError) as exc:
                print(f"文件上传失败：{exc}")
            except Exception as exc:
                print(f"文件上传失败：{exc}")
            continue

        append_message(
            messages,
            {"role": "user", "content": prompt},
            max_messages=history_limit,
        )
        request_messages = []
        files_message = create_uploaded_files_message(uploaded_file_ids)
        if files_message:
            request_messages.append(files_message)
        request_messages.extend(messages)
        try:
            assistant_message, token_usage = request_chat_completion(
                request_messages, tool_definitions
            )
        except OpenAIError as exc:
            print(f"API 请求失败：{exc}")
            continue
        append_message(
            messages,
            serialize_assistant_message(assistant_message),
            max_messages=history_limit,
        )

        if assistant_message.content:
            print(assistant_message.content)
        input_tokens = token_usage["input"]
        output_tokens = token_usage["output"]
        print(
            "[tokens] "
            f"input={input_tokens if input_tokens is not None else 'unknown'}, "
            f"output={output_tokens if output_tokens is not None else 'unknown'}"
        )

        if assistant_message.tool_calls:
            for tool_call in assistant_message.tool_calls:
                func_name = tool_call.function.name
                try:
                    arguments = json.loads(tool_call.function.arguments)
                    if not isinstance(arguments, dict):
                        raise ValueError("工具参数必须是 JSON 对象。")
                    func = tool_handlers[func_name]
                    result = func(**arguments)
                    tool_result = {"ok": True, "result": result}
                except json.JSONDecodeError as exc:
                    tool_result = {"ok": False, "error": f"工具参数不是有效的 JSON：{exc}"}
                except KeyError:
                    tool_result = {"ok": False, "error": f"模型请求了未注册的工具：{func_name}"}
                except FileExistsError as exc:
                    tool_result = {"ok": False, "error": str(exc)}
                except OSError as exc:
                    tool_result = {"ok": False, "error": f"文件操作失败：{exc}"}
                except (TypeError, ValueError) as exc:
                    tool_result = {"ok": False, "error": f"工具参数无效：{exc}"}

                append_message(
                    messages,
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    },
                    max_messages=history_limit,
                )

if __name__ == "__main__":
    run_agent()
