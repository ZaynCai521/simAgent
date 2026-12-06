import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


def resolve_project_path(path):
    """Resolve a tool path and reject anything outside the project directory."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError("文件路径必须是非空字符串。")

    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(PROJECT_ROOT)
    except ValueError as exc:
        raise ValueError("工具只能访问当前项目目录内的文件。") from exc
    return resolved


def write_file(filename, content):
    path = resolve_project_path(filename)
    if not isinstance(content, str):
        raise TypeError("文件内容必须是字符串。")
    try:
        with path.open("x", encoding="utf-8") as file_obj:
            file_obj.write(content)
    except FileExistsError as exc:
        raise FileExistsError(f"文件已存在：{path.relative_to(PROJECT_ROOT)}") from exc
    return f"文件已创建：{path.relative_to(PROJECT_ROOT)}"


def read_file(path):
    file_path = resolve_project_path(path)
    relative_path = file_path.relative_to(PROJECT_ROOT)
    if any(part == ".env" or part.startswith(".env.") for part in relative_path.parts):
        raise PermissionError("出于安全考虑，read_file 不允许读取 .env 配置文件。")
    if not file_path.exists():
        raise FileNotFoundError(f"找不到文件：{relative_path}")
    if not file_path.is_file():
        raise ValueError(f"不是可读取的普通文件：{relative_path}")
    return file_path.read_text(encoding="utf-8")


def list_files(directory="."):
    directory_path = resolve_project_path(directory)
    if not directory_path.is_dir():
        raise ValueError(f"不是目录：{directory_path.relative_to(PROJECT_ROOT)}")
    entries = sorted(directory_path.iterdir(), key=lambda entry: entry.name.casefold())
    return [
        f"{entry.name}/" if entry.is_dir() else entry.name
        for entry in entries
    ]


def get_file_info(path):
    file_path = resolve_project_path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"找不到文件：{file_path.relative_to(PROJECT_ROOT)}")
    result = subprocess.run(
        ["ls", "-alh", "--", str(file_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.rstrip()


class Tool:
    def __init__(self, name, description, properties, required):
        self.name = name
        self.description = description
        self.properties = properties
        self.required = required
        self._validate()

    def _validate(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("工具名称必须是非空字符串。")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("工具说明必须是非空字符串。")
        if not isinstance(self.properties, dict):
            raise TypeError("工具 properties 必须是字典。")
        if not isinstance(self.required, list):
            raise TypeError("工具 required 必须是列表。")
        if not all(isinstance(field, str) for field in self.required):
            raise TypeError("required 中的字段名必须是字符串。")
        unknown_fields = set(self.required) - self.properties.keys()
        if unknown_fields:
            raise ValueError(f"required 中存在未定义字段：{sorted(unknown_fields)}")


def register_tool(tool_obj, func, tool_definitions, tool_handlers):
    if not isinstance(tool_obj, Tool):
        raise TypeError("tool_obj 必须是 Tool 实例。")
    if not callable(func):
        raise TypeError("工具处理函数必须可调用。")
    if tool_obj.name in tool_handlers:
        raise ValueError(f"工具已注册：{tool_obj.name}")

    tool_definitions.append({
        "type": "function",
        "function": {
            "name": tool_obj.name,
            "description": tool_obj.description,
            "parameters": {
                "type": "object",
                "properties": tool_obj.properties,
                "required": tool_obj.required,
                "additionalProperties": False,
            },
        },
    })
    tool_handlers[tool_obj.name] = func


def validate_tool_arguments(tool_definitions, tool_name, arguments):
    if not isinstance(arguments, dict):
        raise ValueError("工具参数必须是 JSON 对象。")

    function_definition = next(
        (
            definition["function"]
            for definition in tool_definitions
            if definition.get("function", {}).get("name") == tool_name
        ),
        None,
    )
    if function_definition is None:
        raise KeyError(f"模型请求了未注册的工具：{tool_name}")

    parameters = function_definition["parameters"]
    properties = parameters.get("properties", {})
    required = parameters.get("required", [])
    missing = set(required) - arguments.keys()
    if missing:
        raise ValueError(f"缺少必填参数：{sorted(missing)}")

    extra = arguments.keys() - properties.keys()
    if extra and parameters.get("additionalProperties", False) is False:
        raise ValueError(f"包含未定义参数：{sorted(extra)}")

    checks = {
        "string": lambda value: isinstance(value, str),
        "integer": lambda value: type(value) is int,
        "number": lambda value: type(value) in (int, float),
        "boolean": lambda value: isinstance(value, bool),
        "object": lambda value: isinstance(value, dict),
        "array": lambda value: isinstance(value, list),
        "null": lambda value: value is None,
    }
    for name, value in arguments.items():
        property_definition = properties.get(name)
        if property_definition is None:
            continue
        expected = property_definition.get("type")
        if expected is None:
            continue
        expected_types = expected if isinstance(expected, list) else [expected]
        if not any(
            checks.get(expected_type, lambda _value: True)(value)
            for expected_type in expected_types
        ):
            raise ValueError(
                f"参数 {name} 类型错误：期望 {expected_types}，"
                f"实际为 {type(value).__name__}。"
            )

    return arguments


def register_default_tools():
    tool_definitions = []
    tool_handlers = {}
    tools = [
        (
            Tool(
                "write_file",
                "在项目目录内创建 UTF-8 文件；不会覆盖已存在的文件。",
                {
                    "filename": {"type": "string", "description": "项目目录内的文件路径"},
                    "content": {"type": "string", "description": "要写入的文本内容"},
                },
                ["filename", "content"],
            ),
            write_file,
        ),
        (
            Tool(
                "read_file",
                "读取项目目录内 UTF-8 文本文件的内容。",
                {"path": {"type": "string", "description": "项目目录内的文件路径"}},
                ["path"],
            ),
            read_file,
        ),
        (
            Tool(
                "list_files",
                "列出项目目录内指定目录的直接子项；目录名以斜杠结尾。",
                {
                    "directory": {
                        "type": "string",
                        "description": "项目目录内的目录路径，省略时列出项目根目录",
                    }
                },
                [],
            ),
            list_files,
        ),
        (
            Tool(
                "get_file_info",
                "返回项目目录内文件或目录的 ls -alh 信息。",
                {"path": {"type": "string", "description": "项目目录内的文件或目录路径"}},
                ["path"],
            ),
            get_file_info,
        ),
    ]

    for tool_obj, handler in tools:
        register_tool(tool_obj, handler, tool_definitions, tool_handlers)
    return tool_definitions, tool_handlers
