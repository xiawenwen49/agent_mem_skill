"""按实例保存可读的操作轨迹和 OpenAI SDK 的逐次 HTTP 调用。"""

import json
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from openai import DefaultHttpxClient


def parse_body(body):
    try:
        return json.loads(body)
    except (ValueError, UnicodeError):
        return body.decode("utf-8", errors="replace")


class AgentLogs:
    def __init__(self, root: Path, model: str, api_key: str):
        self.root = root
        self.model = model
        self._key = api_key
        for folder in ("trajectories", "llm_requests"):
            (root / folder).mkdir(mode=0o700, parents=True, exist_ok=True)

    def encode(self, data, *, indent=None):
        # 只处理字符串值，避免短密钥替换数字或 JSON 语法。
        def redact(value):
            if isinstance(value, dict):
                return {k: redact(v) for k, v in value.items()}
            if isinstance(value, list):
                return [redact(v) for v in value]
            if isinstance(value, str) and self._key:
                return value.replace(self._key, "[REDACTED]")
            return value

        return json.dumps(redact(data), ensure_ascii=False, indent=indent)

    def start(self, issue, initial_messages, recalled):
        if not issue or Path(issue).name != issue:
            raise ValueError("Invalid instance ID")
        self.issue = issue
        self.step = 0
        self.trajectory = {
            "instance_id": issue,
            "model": self.model,
            "retrieved_ids": [r["id"] for r in recalled],
            "messages": list(initial_messages),
            "result": None,
        }

    def save(self):
        path = self.root / "trajectories" / f"{self.issue}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.encode(self.trajectory, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)

    def prompt(self, content):
        self.step += 1
        self.attempt = 0
        self.trajectory["messages"].append({"role": "user", "content": content})
        self.save()

    def action(self, action):
        # 仅在阅读版中转换为工具调用，不修改实际发送给模型的 messages。
        self.trajectory["messages"].append(
            {
                "role": "assistant",
                "content": action.thought,
                "tool_calls": [
                    {
                        "id": f"bash_{self.step}",
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "arguments": json.dumps(
                                {"command": action.command}, ensure_ascii=False
                            ),
                        },
                    }
                ],
            }
        )
        self.save()

    def observation(self, content):
        self.trajectory["messages"].append(
            {
                "role": "tool",
                "tool_call_id": f"bash_{self.step}",
                "content": content,
            }
        )
        self.save()

    def finish(self, outcome):
        if outcome.instance_id != self.issue:
            raise ValueError("Outcome does not match the current instance")
        self.trajectory["result"] = {
            "success": outcome.success,
            "reward": outcome.reward,
            **(outcome.metadata or {}),
        }
        self.save()

    def record_http(self, record):
        self.attempt += 1
        row = {
            "instance_id": self.issue,
            "step": self.step,
            "attempt": self.attempt,
            **record,
        }
        path = self.root / "llm_requests" / f"{self.issue}.jsonl"
        with path.open("a", encoding="utf-8") as file:
            file.write(self.encode(row) + "\n")


class LoggedClient(DefaultHttpxClient):
    """在 SDK 解析响应之前记录每次非流式调用，包括 SDK 内部重试。"""

    def __init__(self, logs):
        super().__init__()
        self.logs = logs

    def send(self, request, **kwargs):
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
