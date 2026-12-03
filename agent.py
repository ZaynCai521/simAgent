import os
import json
from openai import OpenAI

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


def append_message(messages, message):
    messages.append(message)
    if len(messages) > MAX_MESSAGES:
        del messages[:-MAX_MESSAGES]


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
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("请先设置环境变量 DEEPSEEK_API_KEY")

    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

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

    while True:
        prompt = input("prompt: ")
        if prompt == "exit":
            break

        append_message(messages, {"role": "user", "content": prompt})
        assistant_message, token_usage = request_chat_completion(
            messages, tool_definitions
        )
        append_message(messages, serialize_assistant_message(assistant_message))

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
                    }
                )

if __name__ == "__main__":
    run_agent()
