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


tools = []
tool_registry = {}


class Tool:
    def __init__(self, name, description, properties, required):
        self.name = name
        self.description = description
        self.properties = properties
        self.required = required
        self.__post_init__()

    def __post_init__(self):
        if not isinstance(self.name, str):
            raise TypeError("self.name must be a str.")
        if not isinstance(self.description, str):
            raise TypeError("self.description must be a str.")
        if not isinstance(self.properties, dict):
            raise TypeError("self.properties must be a dict.")
        if not isinstance(self.required, list):
            raise TypeError("self.required must be a list.")


def tool_register(tool_obj, func):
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
    tools.append(tool)
    tool_registry[tool_obj.name] = func


def call_llm(message, tools=None):
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[{"role": "user", "content": message}],
        tools=tools,
        tool_choice="auto",
        extra_body={"thinking": {"type": "disabled"}},
    )

    message = response.choices[0].message
    return message


def create_file(filename, content):
    with open(filename, mode="x", encoding="utf-8") as f:
        f.write(content)


def pre_loop():
    create_file_obj = Tool(
        "create_file",
        "Create a file in the current directory",
        {
            "filename": {"type": "string", "description": "Name of the file"},
            "content": {"type": "string", "description": "Content of the file"},
        },
        ["filename", "content"],
    )
    
    tool_register(create_file_obj, create_file) 


def run_agent():
    pre_loop()
    while True:
        prompt = input("prompt: ")
        if prompt == "exit":
            break

        message = call_llm(prompt, tools)

        if message.tool_calls:
            tool_call = message.tool_calls[0]
            arguments = json.loads(tool_call.function.arguments)
            func_name = tool_call.function.name
            func = tool_registry[func_name]
            func(**arguments)
        else:
            print(message.content)


if __name__ == "__main__":
    run_agent()
