import json
from .context import fit_request
from time import sleep

from openai import OpenAI, APIConnectionError, APIStatusError
from src.usage import build_usage_event_from_response

from ..utils.logs import LoggedClient
from .function_call import assistant_message


BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "execute_bash",
        "description": "Run one raw Bash command in the benchmark repository. Use exactly one call per turn.",
        "parameters": {
            "type": "object",
            "properties": {
                "thought": {"type": "string", "description": "Brief action label."},
                "command": {
                    "type": "string",
                    "description": "One non-empty raw Bash command, without Markdown fences.",
                },
            },
            "required": ["thought", "command"],
            "additionalProperties": False,
        },
    },
}


def parse_bash_call(reply, schema):
    """只接受一次完整的原生调用，严格转换成 CLBench 动作。"""
    calls = reply.get("tool_calls") or []
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        raise ValueError("Expected exactly one native execute_bash call")
    call = calls[0]
    fn = call.get("function") or {}
    if (
        not isinstance(fn, dict)
        or not isinstance(call.get("id"), str)
        or not call["id"].strip()
        or call.get("type") != "function"
        or fn.get("name") != "execute_bash"
    ):
        raise ValueError("Invalid execute_bash name or call ID")
    try:
        args = json.loads(fn.get("arguments", ""))
    except (TypeError, ValueError):
        raise ValueError("Invalid JSON in execute_bash arguments") from None
    if (
        not isinstance(args, dict)
        or set(args) != {"thought", "command"}
        or not all(isinstance(v, str) for v in args.values())
    ):
        raise ValueError("Expected exactly two string arguments: thought, command")
    if (
        not args["command"].strip()
        or args["command"].lstrip().startswith("```")
        or "\x00" in args["command"]
    ):
        raise ValueError("Expected a non-empty raw command without Markdown fences")
    return schema.model_validate(args, strict=True)


class StructuredModel:
    """通过原生工具调用为 DefaultAgent.query() 提供单步决策。"""

    def __init__(
        self,
        model,
        record_usage,
        *,
        base_url,
        api_key,
        logs=None,
        temperature=0,
        max_attempts=3,
    ):
        """初始化客户端，为 Solver 的格式和临时网络错误设置共享预算。"""
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("solver_max_attempts must be a positive integer")
        self.max_attempts = max_attempts
        self.temperature = temperature
        self.model = model
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            http_client=LoggedClient(logs) if logs else None,
        )
        # Solver 统一控制重试次数，记忆代理继续使用 SDK 默认重试。
        self.solver_client = self.client.with_options(max_retries=0)
        self.record_usage = record_usage
        self.logs = logs

    def query(self, messages):
        """只重试模型决策，执行权始终属于 CLBench。"""
        correction = []
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self.solver_client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    tools=[BASH_TOOL],
                    tool_choice="auto",
                    messages=[*messages, *correction],
                )
            except (APIConnectionError, APIStatusError) as exc:
                status = getattr(exc, "status_code", None)
                if (
                    status is not None
                    and status not in (408, 409, 429)
                    and status < 500
                ):
                    raise
                reason = f"HTTP {status}" if status else type(exc).__name__
                if attempt < self.max_attempts:
                    sleep(min(2 ** (attempt - 1), 8))
            else:
                # 格式错误的请求也会消耗 token，必须计入使用量。
                self.record_usage(
                    build_usage_event_from_response(model=self.model, response=response)
                )
                try:
                    choices = getattr(response, "choices", None)
                    if (
                        not choices
                        or not getattr(choices[0], "message", None)
                        or choices[0].finish_reason
                        in (
                            "length",
                            "content_filter",
                        )
                    ):
                        raise ValueError("Incomplete model response")
                    reply = assistant_message(response.choices[0].message)
                    self.action = parse_bash_call(reply, self.schema)
                    return reply
                except ValueError as exc:
                    reason = str(exc)
                    # 丢弃非法调用，不把未执行的命令混入正式上下文。
                    correction = [
                        dict(
                            role="user",
                            content=f"Attempt {attempt} rejected: {reason}. No command ran. Call execute_bash exactly once with thought and command. Do not reply with text.",
                        )
                    ]
            if self.logs:
                self.logs.solver_failure(attempt, reason)
            print(f"[solver {attempt}/{self.max_attempts}] {reason}", flush=True)
        # CLBench 通过此错误前缀识别可计零分并继续的单题错误。
        raise RuntimeError(
            f"LLM call failed: solver exhausted {self.max_attempts} attempts ({reason})"
        )


class MemoryModel:
    def __init__(self, solver_model, logs, limit):
        """复用 API 客户端，记忆调用始终使用独立上下文。"""
        self.model, self.logs, self.limit = solver_model, logs, limit

    def ask(self, phase, instruction, data, functions, history):
        """发送原生工具定义和配对的多轮消息，保留服务端推理上下文。"""
        self.logs.phase = phase
        self.logs.attempt = 0
        self.logs.truncated = False
        # 最后一轮仅开放 finish，并明确要求模型选择它。
        forced = len(functions) == 1 and functions[0]["function"]["name"] == "finish"
        request = dict(
            model=self.model.model,
            temperature=self.model.temperature,
            tools=functions,
            tool_choice={"type": "function", "function": {"name": "finish"}}
            if forced
            else "auto",
            messages=[
                {"role": "system", "content": instruction},
                {"role": "user", "content": self.logs.encode(data)},
                *history,
            ],
        )
        request, count, self.logs.truncated = fit_request(
            request, data, self.logs.encode, self.limit
        )
        self.logs.estimated_input_tokens = count
        try:
            response = self.model.client.chat.completions.create(**request)
        except APIStatusError as exc:
            # 部分网关只接受 auto。仍仅暴露 finish，禁止恢复探索权限。
            if not forced or exc.status_code not in (400, 422):
                raise
            request["tool_choice"] = "auto"
            response = self.model.client.chat.completions.create(**request)
        return assistant_message(response.choices[0].message)
