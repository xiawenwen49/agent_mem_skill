"""离线验证两题的调用链。模拟模型、容器与测试判定，不代表真实能力。"""

import json
import os
import sys
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
import run_debug
from src.tasks.codebase_adaptation import task
from src.tasks.codebase_adaptation.evaluator import EvalResult
import httpx

SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def main():
    commands = iter(["ls", SUBMIT, "pwd", SUBMIT])

    with TemporaryDirectory() as folder, patch.dict(os.environ, {}, clear=True):
        env = Path(folder) / ".env"
        env.write_text(
            "LLM_MODEL=mock\nLLM_API_KEY=test-only-key\nLLM_BASE_URL=http://127.0.0.1:8000/v1\n"
        )
        config = run_debug.read_config(env)

    sent = []

    def completion(transport, request):
        assert str(request.url) == config["LLM_BASE_URL"] + "/chat/completions"
        assert request.headers["authorization"] == "Bearer " + config["LLM_API_KEY"]
        assert json.loads(request.content)["model"] == config["LLM_MODEL"]
        sent.append(json.loads(request.content))
        if len(sent) == 1:
            return httpx.Response(
                503, json={"error": {"message": config["LLM_API_KEY"]}}
            )
        content = json.dumps({"thought": "smoke test", "command": next(commands)})
        return httpx.Response(
            200,
            json={
                "id": "mock",
                "model": "mock",
                "object": "chat.completion",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )

    def execute(command):
        if command == SUBMIT:
            return {"submitted": True}
        return {"output": "mock output", "returncode": 0, "exception_info": None}

    with (
        patch.object(sys, "argv", ["run_debug.py", "--count", "2"]),
        patch.object(run_debug, "CONFIG", config),
        patch.object(httpx.HTTPTransport, "handle_request", completion),
        patch.object(
            task.CodebaseAdaptationTask, "_start_container", return_value=None
        ),
        patch.object(task.CodebaseAdaptationTask, "_execute", staticmethod(execute)),
        patch.object(
            task,
            "evaluate_submission",
            side_effect=[EvalResult(True, "mock_pass"), EvalResult(False, "mock_fail")],
        ),
    ):
        path = run_debug.main()
    assert config["LLM_API_KEY"] not in path.read_text()
    trace = json.loads(path.read_text())
    assert trace["result"]["score"] == 0.4875
    assert len(trace["interactions"]) == 4
    first = trace["instance_outcomes"][0]["instance_id"]
    assert trace["interactions"][2]["response"]["metadata"]["retrieved_ids"] == [first]
    assert trace["system_artifacts"]["memory"] == [{"id": first, "commands": ["ls"]}]
    root = path.with_suffix("")
    calls = []
    for index, outcome in enumerate(trace["instance_outcomes"]):
        issue = outcome["instance_id"]
        trajectory = json.loads((root / "trajectories" / f"{issue}.json").read_text())
        assert trajectory["result"]["reward"] == outcome["reward"]
        assert trajectory["retrieved_ids"] == ([first] if index else [])
        messages = trajectory["messages"]
        assert messages[0]["role"] == "system"
        if index:
            assert first in messages[1]["content"]
        turns = trace["interactions"][2 * index : 2 * index + 2]
        for step, turn in enumerate(turns):
            prompt, assistant, tool = messages[
                1 + index + 3 * step : 4 + index + 3 * step
            ]
            assert prompt == {"role": "user", "content": turn["query"]["prompt"]}
            call = assistant["tool_calls"][0]
            assert assistant["role"] == "assistant"
            assert (
                json.loads(call["function"]["arguments"])["command"]
                == turn["response"]["action"]["command"]
            )
            assert tool == {
                "role": "tool",
                "tool_call_id": call["id"],
                "content": turn["observation"]["content"],
            }
        raw = (root / "llm_requests" / f"{issue}.jsonl").read_text()
        assert config["LLM_API_KEY"] not in raw and "Authorization" not in raw
        rows = [json.loads(line) for line in raw.splitlines()]
        assert rows[-1]["step"] == 2 and rows[-1]["attempt"] == 1
        assert rows[-1]["response"]["usage"]["total_tokens"] == 15
        assert rows[-1]["request"]["messages"][-2]["role"] == "user"
        calls.extend(rows)
    assert [row["request"] for row in calls] == sent
    assert [row["status_code"] for row in calls] == [503, 200, 200, 200, 200]
    assert [row["attempt"] for row in calls] == [1, 2, 1, 1, 1]
    assert calls[0]["response"]["error"]["message"] == "[REDACTED]"
    assert "JSON" in calls[0]["request"]["messages"][-1]["content"]
    print("OK: offline simulation only")


if __name__ == "__main__":
    main()
