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


DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
if not DEEPSEEK_API_KEY:
    raise RuntimeError("请先设置环境变量 DEEPSEEK_API_KEY")


tool_definitions = []
tool_handlers = {}


class Tool:
    def __init__(self, name, description, properties, required):
        self.name = name
        self.description = description
        self.properties = properties
        self.required = required
        self._validate()

    def _validate(self):
        if not isinstance(self.name, str):
            raise TypeError("self.name must be a str.")
        if not isinstance(self.description, str):
            raise TypeError("self.description must be a str.")
        if not isinstance(self.properties, dict):
            raise TypeError("self.properties must be a dict.")
        if not isinstance(self.required, list):
            raise TypeError("self.required must be a list.")


def register_tool(tool_obj, func):
    if not isinstance(tool_obj, Tool):
        raise TypeError("Invalid tool object.")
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


def request_chat_completion(user_prompt, tool_definitions=None):
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url="https://api.deepseek.com")

    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[{"role": "user", "content": user_prompt}],
        tools=tool_definitions,
        tool_choice="auto",
        extra_body={"thinking": {"type": "disabled"}},
    )

    assistant_message = response.choices[0].message
    return assistant_message


def create_file(filename, content):
    with open(filename, mode="x", encoding="utf-8") as f:
        f.write(content)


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
    while True:
        prompt = input("prompt: ")
        if prompt == "exit":
            break

        assistant_message = request_chat_completion(prompt, tool_definitions)

        if assistant_message.tool_calls:
            tool_call = assistant_message.tool_calls[0]
            arguments = json.loads(tool_call.function.arguments)
            func_name = tool_call.function.name
            func = tool_handlers[func_name]
            func(**arguments)
        else:
            print(assistant_message.content)


if __name__ == "__main__":
    run_agent()
