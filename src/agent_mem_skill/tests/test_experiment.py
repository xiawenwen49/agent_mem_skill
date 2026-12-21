"""模拟 HTTP、容器与判题，真实执行 CLBench 的状态切换和记录逻辑。"""

import csv
import json
import re
import shutil
import subprocess
import httpx
import pytest
from agent_mem_skill.benchmark import runner
from agent_mem_skill.experiment import experiment
from src.tasks.codebase_adaptation import task
from src.tasks.codebase_adaptation.evaluator import EvalResult

SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


@pytest.mark.parametrize("invalid", [False, "recover", "fail"])
def test_paired(tmp_path, monkeypatch, invalid):
    """覆盖完整 16 次解题、版本隔离和非法反思降级。"""
    calls = []
    reflections = []
    writes = []
    solves = []
    reads = []
    auth = dict(
        model="mock", base_url="http://localhost:8888/v1", api_key="mock-secret"
    )

    def completion(transport, request):
        """根据请求阶段返回可验证的结构化模型输出。"""
        payload = json.loads(request.content)
        messages = payload["messages"]
        prompt = messages[0]["content"]
        calls.append(prompt)
        if prompt.startswith("Memory phase:"):
            data = json.loads(messages[1]["content"])
            assert (
                "Each message should contain exactly one bash command"
                not in messages[1]["content"]
            )
            if "Call finish NOW" in messages[-1]["content"]:
                assert payload["tool_choice"]["function"]["name"] == "finish"
                assert len(payload["tools"]) == 1
            else:
                assert payload["tool_choice"] == "auto"
            functions = {t["function"]["name"] for t in payload["tools"]}
            assert ("write_file" in functions) == prompt.startswith(
                "Memory phase: write"
            )
            assert "finish" in functions
            history = []
            for i in range(2, len(messages) - 1, 2):
                assert messages[i]["reasoning_content"] == "mock context"
                assert messages[i + 1]["role"] == "tool"
                assert (
                    messages[i + 1]["tool_call_id"]
                    == messages[i]["tool_calls"][0]["id"]
                )
                history.append(dict(observation=json.loads(messages[i + 1]["content"])))
            name = "/memory_bank/notes/tests.md"
            if prompt.startswith("Memory phase: reflect") and not history:
                result = dict(tool="read_file", args=dict(path=name))
            elif prompt.startswith("Memory phase: reflect"):
                assert history[0]["observation"]["path"] == name
                # 非法提案会在同一会话内重试，首个 finish 才代表新一轮反思。
                if len(history) == 1:
                    reflections.append(data)
                else:
                    assert invalid and "error" in history[-1]["observation"]
                v = len(reflections)
                result = dict(
                    decision="update",
                    analysis=f"Unused {name} at step 1",
                    updated_read_skill="x" * 4001 if invalid else f"read strategy {v}",
                    updated_write_skill=f"write strategy {v}",
                    change_reason="improve reuse",
                    expected_improvement="less search",
                )
                if len(history) >= 6:
                    # 修正轮次保留两题上下文、工具结果和完整错误反馈。
                    assert functions == {"finish"}
                    assert data == reflections[-1]
                    assert history[-1]["observation"]["errors"][0]["excess"] == 1
                    assert "Validation retry" in messages[-1]["content"]
                    if invalid == "recover":
                        result["updated_read_skill"] = f"read strategy {v}"
                result = dict(tool="finish", args=result)
            elif prompt.startswith("Memory phase: write"):
                if not history:
                    writes.append(data["strategy"])
                    result = dict(
                        tool="write_file",
                        args=dict(path=name, content=f"run pytest {len(writes)}"),
                    )
                else:
                    result = dict(tool="finish", args={})
            else:
                if not history:
                    reads.append((data["strategy"], data))
                    result = dict(tool="list_files", args={})
                elif not history[0]["observation"]:
                    result = dict(tool="finish", args={})
                elif len(history) == 1:
                    result = dict(tool="read_file", args=dict(path=name))
                else:
                    result = dict(
                        tool="finish",
                        args=dict(
                            memory=history[1]["observation"]["content"], sources=[name]
                        ),
                    )
        else:
            assert [t["function"]["name"] for t in payload["tools"]] == ["execute_bash"]
            solves.append(messages)
            result = dict(
                tool="execute_bash", args=dict(thought="submit", command=SUBMIT)
            )
        message = dict(
            role="assistant",
            reasoning_content="mock context",
            content=None,
            tool_calls=[
                dict(
                    id=f"call_{len(calls)}",
                    type="function",
                    function=dict(
                        name=result["tool"], arguments=json.dumps(result["args"])
                    ),
                )
            ],
        )
        return httpx.Response(
            200,
            json=dict(
                id="mock",
                model="mock",
                created=1,
                object="chat.completion",
                choices=[
                    dict(
                        index=0,
                        finish_reason="stop",
                        message=message,
                    )
                ],
                usage=dict(prompt_tokens=8, completion_tokens=2, total_tokens=10),
            ),
        )

    def execute(command):
        """模拟提交，禁止调用真实 Docker。"""
        if command.endswith("git diff"):
            return {"output": "mock patch", "returncode": 0}
        assert command == SUBMIT
        return {"submitted": True}

    def evaluate(*args, **kwargs):
        """让进化组首个配对实例模拟失败，验证差值的方向。"""
        return EvalResult(len(solves) != 10, "mock")

    monkeypatch.setattr(runner, "check_image", lambda image: None)
    monkeypatch.setattr(
        task.CodebaseAdaptationTask, "_start_container", lambda self: None
    )
    monkeypatch.setattr(task.CodebaseAdaptationTask, "_execute", staticmethod(execute))
    monkeypatch.setattr(task, "evaluate_submission", evaluate)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", completion)
    settings = json.loads((runner.ROOT / "config/experiment.json").read_text())
    # 临时启动器只打印继承的 ID，验证真实 Shell 的日志名与 Python 输出一致。
    monkeypatch.delenv("RUN_ID", raising=False)
    if not invalid:
        (tmp_path / "scripts").mkdir()
        script = shutil.copy(
            runner.ROOT / "scripts/run_experiment.sh", tmp_path / "scripts"
        )
        stub = tmp_path / ".venv/bin/python"
        stub.parent.mkdir(parents=True)
        stub.write_text('#!/bin/bash\necho "$RUN_ID"\n')
        stub.chmod(0o700)
        output = subprocess.check_output(["bash", script], text=True)
        (log,) = (tmp_path / "output/log").glob("*.log")
        assert log.read_text().strip() == log.stem == output.splitlines()[-1]
        monkeypatch.setenv("RUN_ID", log.stem)
    summary = experiment(auth, settings, tmp_path)
    (root,) = (tmp_path / "output").glob("experiment_*")
    assert re.fullmatch(r"experiment_[0-9]{8}_[0-9]{6}_[0-9]{6}", root.name)
    if not invalid:
        assert root.name == log.stem
    results = tmp_path / "results" / root.name
    assert json.loads((results / "summary.json").read_text()) == summary
    assert not (root / "summary.json").exists()
    assert not (root / "comparison.csv").exists()
    assert not list(root.rglob("metrics.jsonl"))
    assert {str(f.relative_to(results)) for f in results.rglob("*") if f.is_file()} == {
        "summary.json",
        "comparison.csv",
        "errors.json",
        "reflection_summary.csv",
        "shared/metrics.jsonl",
        "fixed/metrics.jsonl",
        "evolution/metrics.jsonl",
    }
    assert (
        len(solves) == 16
        and len(reads) == 16
        and len(writes) == 17
        and len(reflections) == 8
    )
    failed = invalid == "fail"
    assert summary["status"] == ("completed_with_errors" if failed else "complete")
    assert summary["execution"] == dict(
        planned_instances=16, completed_instances=16, failed_stages=8 if failed else 0
    )
    assert len(json.loads((results / "errors.json").read_text())) == (
        8 if failed else 0
    )
    assert summary["reflection"]["retry_succeeded"] == (
        8 if invalid == "recover" else 0
    )
    assert summary["reflection"]["success_rate"] == (0 if failed else 1)
    with (results / "reflection_summary.csv").open() as stream:
        details = list(csv.DictReader(stream))
    assert len(details) == 8 and details[0]["downstream_reward_delta"] == "-1.0"
    assert details[-1]["downstream_instance"] == ""
    assert details[0]["validation_retries"] == (
        "2" if failed else "1" if invalid else "0"
    )
    assert details[0]["validation_errors"] == (
        "7" if failed else "5" if invalid else "0"
    )
    assert details[0]["validation_retry_tokens"] == (
        "20" if failed else "10" if invalid else "0"
    )
    assert summary["total_tokens"] == 10 * len(calls)
    assert summary["losses"] == 1 and summary["ties"] == 6
    assert summary["paired_reward_delta"] == pytest.approx(-1 / 7)
    assert summary["skill_updates"] == (0 if failed else 8)
    assert summary["downstream_versions"] == (0 if failed else 7)
    assert summary["fixed"]["with_warmup"]["count"] == 9
    assert summary["evolution"]["paired"]["count"] == 7
    prev = reflections[0]["previous"]
    curr = reflections[0]["current"]
    assert prev["trajectory"]["instance_id"].endswith("-534")
    assert curr["trajectory"]["instance_id"].endswith("-540")
    assert prev["changes"]["created"] == curr["injected"]["sources"]
    assert (
        prev["write_operations"][0]["action"]["args"]["content"]
        == curr["injected"]["memory"]
    )
    assert "write_operations" not in curr
    assert all(
        ep["trajectory"]["messages"][-1]["role"] == "tool" for ep in [prev, curr]
    )
    # 第一题写入共享文件，固定分支最后写到 9，进化分支从 1 重新开始。
    assert (root / "shared/memory_bank/notes/tests.md").read_text() == "run pytest 1"
    assert (root / "fixed/memory_bank/notes/tests.md").read_text() == "run pytest 9"
    assert (
        root / "evolution/memory_bank/notes/tests.md"
    ).read_text() == "run pytest 17"
    assert "run pytest 10" in solves[9][1]["content"]
    assert (
        root
        / "evolution/memory_snapshots"
        / curr["trajectory"]["instance_id"]
        / "notes/tests.md"
    ).read_text() == "run pytest 10"
    assert "candidates" not in reads[1][1]
    if not invalid:
        assert "read strategy 1" in reads[9][0]
        assert "write strategy 1" in writes[9]
    assert not (root / "shared/reflections").exists()
    assert not (root / "fixed/reflections").exists()
    assert len(list((root / "fixed/skill_library").glob("v*/write.md"))) == 1
    with (results / "comparison.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 7 and rows[0]["delta_reward"] == "-1.0"
    for name, n in (("shared", 2), ("fixed", 7), ("evolution", 7)):
        folder = root / name
        metrics = [
            json.loads(line)
            for line in (results / name / "metrics.jsonl").read_text().splitlines()
        ]
        assert sum(not m["fork_write_only"] for m in metrics) == n
        trace = json.loads((folder / "benchmark_trace.json").read_text())
        assert len(trace["instance_outcomes"]) == n
        assert len(list((folder / "trajectories/memory_read").glob("*.json"))) == n
        assert metrics[-1]["memory_read_steps"] == 3
        assert metrics[-1]["memory_read_tokens"] == 30
        assert metrics[-1]["memory_file_count"] == 1
        assert metrics[-1]["injected_memory_tokens"] > 0
        if name != "shared":
            assert (
                metrics[0]["memory_read_steps"] == 0
                and metrics[0]["memory_write_steps"] == 2
            )
            assert metrics[0]["memory_files_modified"] == 1
            assert metrics[-1]["memory_write_tokens"] == 20
        if name == "evolution":
            assert len(list((folder / "trajectories/reflection").glob("*.json"))) == 8
            assert metrics[-1]["reflection_tokens"] == (
                80 if failed else 70 if invalid else 20
            )
            assert len(list((folder / "skill_library").glob("v*/read.md"))) == (
                1 if failed else 9
            )
        assert len(list((folder / "trajectories/solver").glob("*.json"))) == n
        for row in trace["instance_outcomes"]:
            trajectory = json.loads(
                (
                    folder / "trajectories/solver" / (row["instance_id"] + ".json")
                ).read_text()
            )
            assert trajectory["result"]["reward"] == row["reward"]
    assert all(
        auth["api_key"] not in f.read_text() for f in tmp_path.rglob("*") if f.is_file()
    )

    assert (
        summary["new_tokens"] == summary["total_tokens"]
        and summary["reused_tokens"] == 0
    )
    if invalid == "recover":
        return
    # 模拟旧版实验缺少分叉文件和校验重试字段，旧进化组失败不影响复用。
    if invalid == "fail":
        (root / "shared/fork.json").unlink()
        for branch in ("shared", "fixed"):
            path = results / branch / "metrics.jsonl"
            old_rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in old_rows:
                for key in (
                    "validation_retry_tokens",
                    "validation_retries",
                    "reflection_steps",
                ):
                    del row[key]
            path.write_text("".join(json.dumps(row) + "\n" for row in old_rows))
    else:
        # 新检查点允许旧进化轨迹不在本机。
        shutil.rmtree(root / "evolution")
    original = {
        p: p.read_bytes()
        for folder in (root, results)
        for p in folder.rglob("*")
        if p.is_file()
    }
    monkeypatch.setenv("RUN_ID", "reuse_test")
    initial = reflections[0]
    reflections.clear()
    calls.clear()
    invalid = False
    resumed = experiment(auth, settings, tmp_path, reuse_from=root.name)
    assert resumed["status"] == "complete"
    assert resumed["reuse_from"] == root.name
    assert len(solves) == 23 and len(reads) == 23 and len(writes) == 25
    assert len(reflections) == 8 and reflections[0] == initial
    assert resumed["new_tokens"] == len(calls) * 10
    assert resumed["reused_tokens"] == sum(
        v["tokens"] for v in summary["fixed"]["usage_including_warmup"].values()
    )
    assert resumed["total_tokens"] == resumed["new_tokens"] + resumed["reused_tokens"]
    target = tmp_path / "output/reuse_test"
    assert (target / "shared/fork.json").exists()
    assert json.loads((target / "config.json").read_text())["reuse_from"] == root.name
    assert (target / "fixed/benchmark_trace.json").read_bytes() == (
        root / "fixed/benchmark_trace.json"
    ).read_bytes()
    assert all(path.read_bytes() == old for path, old in original.items())
    # 校验失败不能自动回退到全量实验，也不产生模型请求。
    calls.clear()
    monkeypatch.setenv("RUN_ID", "wrong_model")
    with pytest.raises(ValueError, match="model"):
        experiment(
            dict(auth, model="another"), settings, tmp_path, reuse_from=root.name
        )
    with pytest.raises(ValueError, match="reuse-from"):
        experiment(auth, settings, tmp_path, reuse_from="../unsafe")
    monkeypatch.setenv("RUN_ID", "missing_fixed")
    (results / "fixed/metrics.jsonl").write_text("")
    with pytest.raises(ValueError, match="fixed"):
        experiment(auth, settings, tmp_path, reuse_from=root.name)
    assert not calls
