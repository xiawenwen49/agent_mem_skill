"""单步工具协议与访问控制，策略文本不能修改权限。"""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool: Literal[
        "list_files",
        "read_file",
        "search",
        "write_file",
        "edit_file",
        "move_file",
        "delete_file",
        "finish",
    ]
    args: dict = Field(default_factory=dict)


class Retrieval(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    memory: str = ""
    sources: list[str] = Field(default_factory=list)


def execute(workspace, action):
    """只允许显式列出的工具，禁止任意方法和宿主机命令。"""
    args = action.args
    if any(
        not isinstance(v, str) and not (k == "offset" and type(v) is int)
        for k, v in args.items()
    ):
        raise ValueError("Expected text arguments and integer offset")
    if action.tool == "list_files":
        return workspace.files(args.get("path", "/memory_bank"))
    if action.tool == "read_file":
        return workspace.read(**args)
    if action.tool == "search":
        return workspace.search(**args)
    return workspace.change(action.tool, **args)


def function_tools(phase, finish_schema):
    """按阶段生成原生函数列表，只向写入阶段开放文件修改能力。"""
    tools = []

    def add(name, description, required="", optional=""):
        """为文件工具构造参数约束，offset 为字符偏移。"""
        properties = {
            k: {"type": "integer", "minimum": 0}
            if k == "offset"
            else {"type": "string"}
            for k in required.split() + optional.split()
        }
        schema = {
            "type": "object",
            "properties": properties,
            "required": required.split(),
            "additionalProperties": False,
        }
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": schema,
                },
            }
        )

    add(
        "list_files",
        "List files recursively under path (default /memory_bank/).",
        optional="path",
    )
    add("read_file", "Read up to 8000 characters of a memory file.", "path", "offset")
    add(
        "search",
        "Search literal text under a directory and return matching snippets.",
        "query",
        "path",
    )
    if phase == "write":
        add(
            "write_file",
            "Create or replace a text file including parent directories.",
            "path content",
        )
        add("edit_file", "Replace exactly one occurrence in a file.", "path old new")
        add("move_file", "Move a file to a new unused path.", "path destination")
        add("delete_file", "Delete a single obsolete file.", "path")
    add(
        "finish",
        {
            "read": "Return relevant memory and cited paths, or empty arguments if none.",
            "write": "Commit file changes and end the session.",
            "reflect": "Submit a skill proposal or keep the current skills.",
        }[phase],
    )
    if finish_schema:
        # 内联嵌套模型，避免网关无法解析 Pydantic 的局部引用。
        schema = finish_schema.model_json_schema()
        defs = schema.pop("$defs", {})

        def inline(value):
            """展开非递归的反思证据和分析类型。"""
            if isinstance(value, list):
                return [inline(v) for v in value]
            if isinstance(value, dict):
                if "$ref" in value:
                    return inline(defs[value["$ref"].split("/")[-1]])
                return {
                    k: inline(v)
                    for k, v in value.items()
                    if k not in ("title", "default")
                }
            return value

        tools[-1]["function"]["parameters"] = inline(schema)
    return tools
