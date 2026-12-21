"""按实例保存可读的操作轨迹和 OpenAI SDK 的逐次 HTTP 调用。"""

import json
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from openai import DefaultHttpxClient


def parse_body(body):
    """解析响应体，保留非 JSON 文本。"""
    try:
        return json.loads(body)
    except (ValueError, UnicodeError):
        return body.decode("utf-8", errors="replace")


class AgentLogs:
    def __init__(self, root: Path, model: str, api_key: str):
        """初始化实验日志组件。"""
        self.root = root
        self.solver_folder = "trajectories"
        self.memory_step = 0
        self.validation_retry = False
        self.model = model
        self._key = api_key
        for folder in ("trajectories", "llm_requests"):
            (root / folder).mkdir(mode=0o700, parents=True, exist_ok=True)

    def encode(self, data, *, indent=None):
        """递归脱敏并序列化日志。"""

        # 只处理字符串值，避免短密钥替换数字或 JSON 语法。
        def redact(value):
            """清除字符串中的 API 密钥。"""
            if isinstance(value, dict):
                return {k: redact(v) for k, v in value.items()}
            if isinstance(value, list):
                return [redact(v) for v in value]
            if isinstance(value, str) and self._key:
                return value.replace(self._key, "[REDACTED]")
            return value

        return json.dumps(redact(data), ensure_ascii=False, indent=indent)

    def dump(self, name, data):
        """原子写入已脱敏的实验文件。"""
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.encode(data, indent=2) + "\n")
        tmp.replace(path)

    def begin(self, issue):
        """检索前即建立实例日志上下文。"""
        if not issue or Path(issue).name != issue:
            raise ValueError("Invalid instance ID")
        self.issue = issue
        self.step = 0
        self.phase = "solver"
        self.attempt = 0
        self.estimated_input_tokens = None
        self.truncated = False

    def start(self, issue, initial_messages, recalled):
        """初始化包含实际注入内容的轨迹。"""
        self.trajectory = {
            "instance_id": issue,
            "model": self.model,
            "retrieved_ids": recalled["sources"]
            if isinstance(recalled, dict)
            else [r["id"] for r in recalled],
            "messages": list(initial_messages),
            "result": None,
        }

    def save(self):
        """原子保存当前实例轨迹。"""
        self.dump(f"{self.solver_folder}/{self.issue}.json", self.trajectory)

    def prompt(self, content):
        """记录新一步输入。"""
        self.phase = "solver"
        self.estimated_input_tokens = None
        self.truncated = False
        self.step += 1
        self.attempt = 0
        self.trajectory["messages"].append({"role": "user", "content": content})
        self.save()

    def solver_failure(self, attempt, reason):
        """记录未执行的请求，避免把重试算作新的命令。"""
        self.trajectory.setdefault("solver_failures", []).append(
            dict(step=self.step, attempt=attempt, reason=reason)
        )
        self.save()

    def action(self, message, action):
        """保留真实调用参数和 ID，阅读轨迹仅显示简短动作标签。"""
        self.trajectory["messages"].append(
            dict(
                role="assistant",
                content=action.thought,
                tool_calls=message["tool_calls"],
            )
        )
        self.save()

    def observation(self, content, call_id):
        """按调用 ID 配对工具结果，系统错误单独保存。"""
        if call_id:
            self.trajectory["messages"].append(
                dict(role="tool", tool_call_id=call_id, content=content)
            )
        else:
            self.trajectory["system_error"] = content
        self.save()

    def finish(self, outcome):
        """关联官方评分与实例轨迹。"""
        if outcome.instance_id != self.issue:
            raise ValueError("Outcome does not match the current instance")
        self.trajectory["result"] = {
            "regret": outcome.raw_metric_value,
            "success": outcome.success,
            "reward": outcome.reward,
            **(outcome.metadata or {}),
        }
        self.save()

    def record_http(self, record):
        """按阶段追加 HTTP 请求与响应。"""
        self.attempt += 1
        row = {
            "instance_id": self.issue,
            "step": self.step if self.phase == "solver" else self.memory_step,
            "attempt": self.attempt,
            "phase": self.phase,
            "validation_retry": self.phase == "reflect" and self.validation_retry,
            "truncated": self.truncated,
            "estimated_input_tokens": self.estimated_input_tokens,
            **record,
        }
        path = self.root / "llm_requests" / f"{self.issue}.jsonl"
        with path.open("a", encoding="utf-8") as file:
            file.write(self.encode(row) + "\n")


class LoggedClient(DefaultHttpxClient):
    """在 SDK 解析响应之前记录每次非流式调用，包括 SDK 内部重试。"""

    def __init__(self, logs):
        """初始化实验日志组件。"""
        super().__init__()
        self.logs = logs

    def send(self, request, **kwargs):
        """在 SDK 解析前记录每一次请求尝试。"""
        start = monotonic()
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "method": request.method,
            "path": request.url.path,
            "request": parse_body(request.content),
            "status_code": None,
            "response": None,
        }
        try:
            response = super().send(request, **kwargs)
            record["status_code"] = response.status_code
            record["response"] = parse_body(response.content)
            return response
        except Exception as exc:
            record["error"] = type(exc).__name__
            raise
        finally:
            record["elapsed_ms"] = round((monotonic() - start) * 1000, 2)
            self.logs.record_http(record)
