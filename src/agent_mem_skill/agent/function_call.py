"""OpenAI Chat Completions 工具调用兼容性检查。"""

import json
import secrets


def assistant_message(message):
    """保留工具调用和服务端返回的推理上下文，供同一会话回传。"""
    return message.model_dump(
        include={"role", "content", "tool_calls", "reasoning_content"},
        exclude_none=True,
    )


def probe(client, model):
    """通过随机工具返回值确认两轮调用确实连通。"""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_code",
                "description": "Return the code for a label.",
                "parameters": {
                    "type": "object",
                    "properties": {"label": {"type": "string"}},
                    "required": ["label"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    messages = [
        {
            "role": "user",
            "content": "Call lookup_code exactly once with label demo. After its result reply with the returned code only.",
        }
    ]

    def request():
        """使用与记忆代理相同的原生工具调用格式。"""
        return (
            client.chat.completions.create(
                model=model, messages=messages, tools=tools, tool_choice="auto"
            )
            .choices[0]
            .message
        )

    first = request()
    if len(first.tool_calls or []) != 1:
        raise RuntimeError("首轮没有返回单个结构化 tool_call。")
    call = first.tool_calls[0]
    if (
        not call.id
        or call.function.name != "lookup_code"
        or json.loads(call.function.arguments) != {"label": "demo"}
    ):
        raise RuntimeError("首轮工具名称、ID 或参数不匹配。")
    # 只有第二轮的工具消息包含随机值，排除模型凭提示猜答案。
    code = secrets.token_hex(5)
    messages.extend(
        [
            assistant_message(first),
            {"role": "tool", "tool_call_id": call.id, "content": code},
        ]
    )
    second = request()
    if second.tool_calls or code not in (second.content or ""):
        raise RuntimeError("已收到 tool_calls，但第二轮未正确使用工具结果。")
