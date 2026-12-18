"""检查记忆输入边界及离线执行保护。"""

import json
import subprocess
from types import SimpleNamespace

import pytest

from agent_mem_skill.benchmark.runner import ROOT
from agent_mem_skill.agent.model import MemoryModel
from agent_mem_skill.memory.bank import MemoryBank
from agent_mem_skill.memory.tools import Action, execute
from agent_mem_skill.agent.memory_agent import MemoryAgent, StepLimit
from agent_mem_skill.utils.logs import AgentLogs


def test_files(tmp_path):
    """验证多文件增删改、目录重组、检索与只读限制。"""
    bank = MemoryBank(tmp_path / "bank")
    with bank.transaction() as w:
        w.change("write_file", "docs/a.md", content="abc")
        w.change("edit_file", "docs/a.md", old="b", new="XYZ")
        w.change("move_file", "docs/a.md", destination="/memory_bank/b.json")
        w.change("write_file", "extra", content="remove")
        w.change("delete_file", "extra")
    view = bank.view()
    assert view.files() == ["/memory_bank/b.json"]
    assert view.read("b.json")["content"] == "aXYZc"
    assert view.search("xyz")[0]["path"] == "/memory_bank/b.json"
    with pytest.raises(ValueError):
        execute(view, Action(tool="delete_file", args={"path": "b.json"}))
    assert view.files() == ["/memory_bank/b.json"]


def test_isolation(tmp_path):
    """拒绝父路径、其他绝对路径、符号链接和硬链接。"""
    bank = MemoryBank(tmp_path / "bank")
    outside = tmp_path / "outside"
    outside.write_text("secret")
    with bank.transaction() as w:
        (w.root / "link").symlink_to(tmp_path)
        (w.root / "alias").hardlink_to(outside)
        for name in (
            "../outside",
            "/memory_bank/../outside",
            "/etc/passwd",
            "link/outside",
            "alias",
        ):
            with pytest.raises(ValueError):
                w.change("write_file", name, content="bad")
            with pytest.raises(ValueError):
                w.read(name)
        (w.root / "link").unlink()
        (w.root / "alias").unlink()
    assert outside.read_text() == "secret"


def test_rollback_and_sources(tmp_path):
    """未 finish 的写入必须回滚，未读取的来源不能注入。"""
    bank = MemoryBank(tmp_path / "bank")
    logs = AgentLogs(tmp_path / "logs", "test", "test-key")
    logs.begin("task")
    actions = iter(
        [
            Action(tool="write_file", args=dict(path="a", content="temp")),
            Action(tool="finish", args=dict(memory="unknown", sources=["missing"])),
        ]
    )

    def ask(*args):
        """模拟结构化动作。"""
        action = next(actions)
        return dict(
            role="assistant",
            tool_calls=[
                dict(
                    type="function",
                    id="one",
                    function=dict(name=action.tool, arguments=json.dumps(action.args)),
                )
            ],
        )

    agent = MemoryAgent(ask, logs, {"write": 1, "read": 1})
    with pytest.raises(StepLimit), bank.transaction() as workspace:
        agent.write({}, {}, {"write": "write"}, workspace, [])
    assert bank.view().files() == []
    with pytest.raises(StepLimit):
        agent.read("task", {"read": "read"}, bank.view(), [])


def test_truncation(tmp_path):
    """超过预算时缩短工具输出，保留原始轨迹和最终判定。"""
    logs = AgentLogs(tmp_path, "test", "test-key")
    logs.begin("task")

    def create(**kwargs):
        """检查发给模型的数据，模拟返回空选择。"""
        body = kwargs["messages"][1]["content"]
        from agent_mem_skill.agent.context import estimate

        assert estimate(kwargs) <= 1800 and "PASSED" in body and "[...]" in body
        from openai.types.chat import ChatCompletionMessage

        reply = ChatCompletionMessage(role="assistant", content="test")
        return SimpleNamespace(choices=[SimpleNamespace(message=reply)])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    model = MemoryModel(
        SimpleNamespace(client=client, model="test", temperature=0), logs, 2000
    )
    data = {
        "trajectory": {
            "messages": [
                dict(role="tool", content="abc def 123 " * 2000),
                dict(role="tool", content="PASSED"),
            ]
        }
    }
    model.ask("write", "test", data, [], [])
    assert logs.truncated and len(data["trajectory"]["messages"][0]["content"]) == 24000


def test_local_only(tmp_path):
    """用假 Docker 验证禁止拉取，避免访问实际守护进程。"""
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/bash\necho "$@"\n')
    docker.chmod(0o700)
    env = {"PATH": str(tmp_path) + ":/usr/bin:/bin"}
    script = ROOT / "scripts/docker_local.sh"
    assert (
        subprocess.check_output([script, "run", "test"], env=env, text=True).strip()
        == "run --pull=never test"
    )
    assert subprocess.run([script, "pull", "test"], env=env).returncode != 0


def test_versions():
    """keep 不变更版本，单侧更新保留另一侧，最后一版标明待验证。"""
    from agent_mem_skill.memory.skill_library import SkillLibrary

    library = SkillLibrary(ROOT / "input/skills")
    old = library.current()
    library.commit(SimpleNamespace(decision="keep"), "a", "b", False)
    assert library.current() == old
    update = SimpleNamespace(
        decision="update",
        updated_read_skill=None,
        updated_write_skill="Summarize test results",
        change_reason="reuse",
    )
    library.commit(update, "b", "c", True)
    assert library.current()["read"] == old["read"]
    assert library.current()["awaiting_downstream_at_end"]
    assert library.current()["parent"] == "v0"


def test_committed_diff_and_rollback(tmp_path):
    """快照保留各题时点的内容，异常副本不会影响已提交的文件。"""
    from agent_mem_skill.memory.snapshot import contents, snapshot

    bank = MemoryBank(tmp_path / "memory_bank")
    logs = AgentLogs(tmp_path, "test", "mock-secret")
    logs.begin("first")
    with bank.transaction() as work:
        work.change("write_file", "notes/test.md", content="old")
        work.change("write_file", "obsolete", content="extra")
    snapshot(logs, bank, {})
    before = contents(bank.view())
    with pytest.raises(RuntimeError), bank.transaction() as work:
        work.change("delete_file", "notes/test.md")
        raise RuntimeError("model error")
    assert contents(bank.view()) == before
    logs.begin("second")
    with bank.transaction() as work:
        work.change("edit_file", "notes/test.md", old="old", new="新")
        work.change("delete_file", "obsolete")
    changes = snapshot(logs, bank, before)
    assert changes["size_bytes"] == 3
    assert changes["modified"] == ["/memory_bank/notes/test.md"]
    assert changes["deleted"] == ["/memory_bank/obsolete"]
    assert (tmp_path / "memory_snapshots/first/notes/test.md").read_text() == "old"
    diff = json.loads((tmp_path / "memory_diffs/second.json").read_text())
    assert "+新" in diff["patches"]["/memory_bank/notes/test.md"]


def test_last_turn_forces_finish(tmp_path):
    """最后一步必须使用原生 finish，策略和工具历史不能改变协议。"""
    from openai.types.chat import ChatCompletionMessage
    from agent_mem_skill.agent.context import estimate

    logs = AgentLogs(tmp_path / "logs", "mock", "mock-key")
    logs.begin("issue")
    bank = MemoryBank(tmp_path / "bank")
    (bank.root / "INDEX.md").write_text("abc {}[]@# 123! " * 6000)
    requests = []

    def create(**request):
        """首轮读取长文件，末轮检查强制提交和上下文预算。"""
        requests.append(request)
        messages = request["messages"]
        assert "never end on a tool call" not in messages[0]["content"]
        assert estimate(request) <= 2700
        if len(requests) == 1:
            assert "2 turns left" in messages[0]["content"]
            name, args = "read_file", dict(path="INDEX.md")
        else:
            assert request["tool_choice"]["function"]["name"] == "finish"
            assert [t["function"]["name"] for t in request["tools"]] == ["finish"]
            assert messages[-3]["reasoning_content"] == "context"
            assert messages[-2]["tool_call_id"] == "call1"
            assert "finish NOW" in messages[-1]["content"]
            name, args = "finish", dict(memory="abc", sources=["INDEX.md"])
        result = ChatCompletionMessage(
            role="assistant",
            reasoning_content="context",
            tool_calls=[
                dict(
                    type="function",
                    id=f"call{len(requests)}",
                    function=dict(name=name, arguments=json.dumps(args)),
                )
            ],
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=result)])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    model = MemoryModel(
        SimpleNamespace(client=client, model="mock", temperature=0), logs, 3000
    )
    agent = MemoryAgent(model.ask, logs, {"read": 2})
    result = agent.read("abc", dict(read="never end on a tool call"), bank.view(), [])
    assert result["sources"] == ["/memory_bank/INDEX.md"]
    assert len(requests) == 2 and logs.truncated


def test_conflicting_proposal():
    """复现旧 v2 的冲突文本并验证提案被拒绝。"""
    from agent_mem_skill.evolution.reflector import Proposal

    with pytest.raises(ValueError, match="termination instructions"):
        Proposal(
            decision="update",
            analysis=dict(
                write_quality="",
                read_quality="",
                memory_utilization="",
                missed_opportunities="",
            ),
            evidence=[],
            change_reason="change",
            expected_improvement="test",
            updated_read_skill="Always finish with a summary - never end on a tool call.",
        )


def test_named_finish_fallback(tmp_path):
    """网关拒绝指定函数名时，兼容请求仍只提供 finish。"""
    import httpx
    from openai import BadRequestError
    from openai.types.chat import ChatCompletionMessage

    choices = []

    def create(**kwargs):
        """模拟只接受 auto 的网关。"""
        assert [t["function"]["name"] for t in kwargs["tools"]] == ["finish"]
        choices.append(kwargs["tool_choice"])
        if len(choices) == 1:
            response = httpx.Response(
                400, request=httpx.Request("POST", "https://mock.invalid")
            )
            raise BadRequestError(
                "unsupported tool_choice", response=response, body=None
            )
        reply = ChatCompletionMessage(
            role="assistant",
            tool_calls=[
                dict(
                    type="function",
                    id="done",
                    function=dict(name="finish", arguments="{}"),
                )
            ],
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=reply)])

    logs = AgentLogs(tmp_path / "logs", "mock", "key")
    logs.begin("issue")
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    model = MemoryModel(
        SimpleNamespace(client=client, model="mock", temperature=0), logs, 3000
    )
    agent = MemoryAgent(model.ask, logs, {"read": 1})
    assert (
        agent.read(
            "issue", {"read": "search"}, MemoryBank(tmp_path / "bank").view(), []
        )["memory"]
        == ""
    )
    assert choices == [{"type": "function", "function": {"name": "finish"}}, "auto"]


def test_reflection_budget_preserves_evidence():
    """两题的评测结果、文件来源与原始轨迹在压缩后仍可追溯。"""
    from agent_mem_skill.agent.context import fit_request, estimate

    large = "example path #12 " + ("abc 1234 " * 4000)
    episode = dict(
        trajectory=dict(
            messages=[
                dict(role="tool", content=large),
                dict(role="tool", content="PASSED"),
            ],
            result=dict(reward=0.75),
        ),
        read_operations=[dict(observation=[dict(path="file.md", text=large)])],
        write_operations=[dict(action=dict(args=dict(content=large)))],
    )
    data = dict(previous=episode, current=episode)
    request = dict(
        messages=[
            dict(role="system", content="fixed"),
            dict(role="user", content=json.dumps(data)),
        ]
    )
    compact, count, truncated = fit_request(request, data, json.dumps, 4000)
    assert truncated and count == estimate(compact) <= 3600
    for item in json.loads(compact["messages"][1]["content"]).values():
        assert item["trajectory"]["result"]["reward"] == 0.75
        assert item["read_operations"][0]["observation"]["paths"] == ["file.md"]
    assert episode["write_operations"][0]["action"]["args"]["content"] == large
