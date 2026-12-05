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
    if not file_path.is_file():
        raise ValueError(f"不是可读取的普通文件：{file_path.relative_to(PROJECT_ROOT)}")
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
            },
        },
    })
    tool_handlers[tool_obj.name] = func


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
