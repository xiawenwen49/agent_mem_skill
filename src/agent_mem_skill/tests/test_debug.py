"""离线验证两题的调用链。模拟模型、容器与测试判定，不代表真实能力。"""

import json
import os
import sys
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
from agent_mem_skill.benchmark import runner as run_debug
from src.tasks.codebase_adaptation.prompts import _SYSTEM_TEMPLATE
from src.tasks.codebase_adaptation import task
from src.tasks.codebase_adaptation.evaluator import EvalResult
import httpx

SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


def test_debug(tmp_path):
    """验证原调试入口、重试和脱敏。"""
    commands = iter(["ls", SUBMIT, "pwd", SUBMIT])

    with TemporaryDirectory() as folder, patch.dict(os.environ, {}, clear=True):
        env = Path(folder) / ".env"
        env.write_text(
            "LLM_MODEL=mock\nLLM_API_KEY=test-only-key\nLLM_BASE_URL=http://127.0.0.1:8000/v1\n"
        )
        config = run_debug.read_config(env)

    sent = []
    executed = []

    def completion(transport, request):
        """模拟模型请求和暂时性错误。"""
        assert str(request.url) == config["LLM_BASE_URL"] + "/chat/completions"
        assert request.headers["authorization"] == "Bearer " + config["LLM_API_KEY"]
        assert json.loads(request.content)["model"] == config["LLM_MODEL"]
        sent.append(json.loads(request.content))
        if len(sent) == 1:
            return httpx.Response(
                503, json={"error": {"message": config["LLM_API_KEY"]}}
            )
        assert sent[-1]["tools"][0]["function"]["name"] == "execute_bash"
        if len(sent) == 3:
            # 复现真实故障：网关返回 HTTP 200，但内容是原始 DSML。
            message = dict(role="assistant", content="<｜｜DSML｜｜ calls>bad")
        else:
            content = json.dumps({"thought": "smoke test", "command": next(commands)})
            message = dict(
                role="assistant",
                reasoning_content="mock context",
                tool_calls=[
                    dict(
                        id=f"native_{len(sent)}",
                        type="function",
                        function=dict(name="execute_bash", arguments=content),
                    )
                ],
            )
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
                        "finish_reason": "tool_calls",
                        "message": message,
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
        """模拟命令执行与提交。"""
        executed.append(command)
        if command == SUBMIT:
            return {"submitted": True}
        return {"output": "mock output", "returncode": 0, "exception_info": None}

    with (
        patch.object(sys, "argv", ["run_debug.py", "--count", "2"]),
        patch.object(run_debug, "CONFIG", config),
        patch.object(run_debug, "ROOT", tmp_path),
        patch.object(run_debug, "check_image"),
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
            assert prompt["content"] == turn["query"]["prompt"].replace(
                _SYSTEM_TEMPLATE,
                "Call execute_bash once with a brief thought label and one raw command.",
                1,
            )
            assert "respond with a JSON object" not in prompt["content"]
            call = assistant["tool_calls"][0]
            assert assistant["role"] == "assistant"
            assert (
                call["id"].startswith("native_")
                and call["function"]["name"] == "execute_bash"
            )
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
        assert rows[-1]["step"] == 2
        assert rows[-1]["response"]["usage"]["total_tokens"] == 15
        history = rows[-1]["request"]["messages"]
        answer = next(m for m in history if m["role"] == "assistant")
        observation = next(m for m in history if m["role"] == "tool")
        assert answer["reasoning_content"] == "mock context"
        assert answer["tool_calls"][0]["id"] == observation["tool_call_id"]
        assert observation["content"] == turns[0]["observation"]["content"]
        calls.extend(rows)
    assert [row["request"] for row in calls] == sent
    assert [row["status_code"] for row in calls] == [503, 200, 200, 200, 200, 200]
    assert [row["attempt"] for row in calls] == [1, 2, 1, 2, 1, 1]
    assert calls[0]["response"]["error"]["message"] == "[REDACTED]"
    assert "No command ran" in sent[3]["messages"][-1]["content"]
    assert executed.count("ls") == executed.count("pwd") == 1
    assert executed.count(SUBMIT) == 2
    print("OK: offline simulation only")


def test_exhaustion_then_next_instance(tmp_path, monkeypatch):
    """第一题连续返回无效动作，验证不会执行命令且下一题仍可得分。"""
    requests = []
    executed = []

    def completion(transport, request):
        """依次返回双调用、损坏参数、空命令和下一题的合法提交。"""
        requests.append(json.loads(request.content))
        attempt = len(requests)
        arguments = json.dumps(
            {"command": " " if attempt == 3 else SUBMIT, "thought": "submit"}
        )
        if attempt == 2:
            arguments = "{malformed"
        calls = [
            dict(
                id=f"id_{i}",
                type="function",
                function=dict(name="execute_bash", arguments=arguments),
            )
            for i in range(2 if attempt == 1 else 1)
        ]
        return httpx.Response(
            200,
            json=dict(
                id="mock",
                model="mock",
                object="chat.completion",
                created=1,
                choices=[
                    dict(
                        index=0,
                        finish_reason="tool_calls",
                        message=dict(role="assistant", tool_calls=calls),
                    )
                ],
                usage=dict(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            ),
        )

    def execute(command):
        """只允许成功题的提交和判题读取补丁。"""
        executed.append(command)
        if command == SUBMIT:
            return {"submitted": True}
        assert command.endswith("git diff")
        return {"output": "patch", "returncode": 0, "exception_info": None}

    monkeypatch.setattr(run_debug, "check_image", lambda image: None)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", completion)
    monkeypatch.setattr(
        task.CodebaseAdaptationTask, "_start_container", lambda self: None
    )
    monkeypatch.setattr(task.CodebaseAdaptationTask, "_execute", staticmethod(execute))
    monkeypatch.setattr(
        task, "evaluate_submission", lambda *a, **kw: EvalResult(True, "mock_pass")
    )
    path = run_debug.run(
        [0, 1],
        tmp_path / "trial.json",
        dict(model="mock", base_url="http://localhost/v1", api_key="test-only"),
    )
    trace = json.loads(path.read_text())
    first, second = trace["instance_outcomes"]
    assert first["reward"] == 0 and first["metadata"]["eval_status"] == "system_error"
    assert second["success"] and second["reward"] == 1
    assert len(requests) == 4 and executed.count(SUBMIT) == 1
    assert "No command ran" not in str(requests[-1])
    trajectory = json.loads(
        (tmp_path / "trial/trajectories" / (first["instance_id"] + ".json")).read_text()
    )
    assert len(trajectory["solver_failures"]) == 3
    assert all(m["role"] != "tool" for m in trajectory["messages"])


def test_unauthorized_stops(monkeypatch):
    """认证失败不能浪费重试预算，也不能误计为模型解题失败。"""
    import pytest
    from openai import AuthenticationError
    from agent_mem_skill.agent.model import StructuredModel

    requests = []

    def deny(transport, request):
        """模拟网关拒绝密钥。"""
        requests.append(request)
        return httpx.Response(401, json={"error": {"message": "denied"}})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", deny)
    model = StructuredModel(
        "mock", lambda event: None, base_url="http://localhost/v1", api_key="mock"
    )
    with model.client, pytest.raises(AuthenticationError):
        model.query([dict(role="user", content="test")])
    assert len(requests) == 1
