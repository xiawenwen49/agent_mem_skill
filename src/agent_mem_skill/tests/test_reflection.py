"""离线覆盖反思校验、预算耗尽和状态记录。"""

import json
from types import SimpleNamespace

import pytest

from agent_mem_skill.agent.memory_agent import MemoryAgent, StepLimit
from agent_mem_skill.evolution.reflector import Reflector
from agent_mem_skill.evolution.validation import validate_proposal, validation_details
from agent_mem_skill.utils.logs import AgentLogs
from agent_mem_skill.utils.metrics import execution_status, report


SETTINGS = dict(skill_target_chars=3000, skill_max_chars=4000, max_validation_retries=2)


def update(size):
    """生成只更改写入策略的候选。"""
    return dict(
        analysis="Step 1",
        decision="update",
        updated_write_skill="字" * size,
        change_reason="reuse",
        expected_improvement="less search",
    )


def test_validation():
    """检查两侧同时超长时的完整反馈以及合法的保留。"""
    assert (
        validate_proposal(dict(analysis="ok", decision="keep"), SETTINGS).decision
        == "keep"
    )
    with pytest.raises(ValueError) as error:
        validate_proposal(dict(update(4002), updated_read_skill="a" * 4001), SETTINGS)
    details = validation_details(error.value)
    assert [
        (e["field"], e["actual_length"], e["max_length"], e["excess"]) for e in details
    ] == [("updated_read_skill", 4001, 4000, 1), ("updated_write_skill", 4002, 4000, 2)]


def session(tmp_path, replies, enabled=True):
    """构造单步反思并记录所有实际请求阶段。"""
    phases = []

    def ask(phase, instruction, data, offered, history):
        """返回预先设定的工具响应，禁止任何网络访问。"""
        phases.append(phase)
        raw = replies.pop(0)
        if raw is None:
            return dict(role="assistant", content="no submission")
        return dict(
            role="assistant",
            tool_calls=[
                dict(
                    id=str(len(phases)),
                    type="function",
                    function=dict(name="finish", arguments=raw),
                )
            ],
        )

    logs = AgentLogs(tmp_path, "mock", "")
    logs.begin("issue")
    agent = MemoryAgent(ask, logs, dict(reflect=1))
    return Reflector(
        agent, "reflect", dict(SETTINGS, max_validation_retries=2 if enabled else 0)
    ), phases


@pytest.mark.parametrize("size", [3000, 3001, 4000])
def test_soft_limit(tmp_path, size):
    """复现旧版 3001 字符并确认无需额外修复。"""
    reflector, phases = session(tmp_path, [json.dumps(dict(update(size), evidence=[]))])
    assert reflector.reflect({}, {}, {}, None).updated_read_skill is None
    assert bool(reflector.stats["warnings"]) == (size > 3000)
    assert phases == ["reflect"]


@pytest.mark.parametrize(
    "raw,enabled", [(None, True), ("{}", True), (json.dumps(update(4001)), False)]
)
def test_skip_retry(tmp_path, raw, enabled):
    """无候选或关闭修复时不增加调用。"""
    reflector, phases = session(tmp_path, [raw], enabled)
    with pytest.raises(StepLimit):
        reflector.reflect({}, {}, {}, None)
    assert phases == ["reflect"]


def test_malformed_json(tmp_path):
    """格式损坏的候选在原会话修正，原始错误仍可回放。"""
    raw = '{"analysis":broken,"decision":"keep"}'
    reflector, phases = session(
        tmp_path, [raw, json.dumps(dict(analysis="broken", decision="keep"))]
    )
    assert reflector.reflect({}, {}, {}, None).decision == "keep"
    assert phases == ["reflect", "reflect"]
    assert reflector.stats["failures"][0]["candidate"] == raw


def test_interrupted(tmp_path):
    """中断时保留实际进度，缺少配对时不计算差值。"""
    shared = SimpleNamespace(
        mode="shared",
        rows=[
            dict(instance_id="1", fork_write_only=False, errors=[], system_error=True)
        ],
    )
    empty = SimpleNamespace(rows=[])
    result = execution_status(tmp_path, [shared], KeyboardInterrupt())
    assert result["execution"] == dict(
        planned_instances=16, completed_instances=1, failed_stages=1
    )
    assert (
        json.loads((tmp_path / "errors.json").read_text())[1]["error"]
        == "KeyboardInterrupt"
    )
    assert report(tmp_path, shared, empty, empty)["status"] == "incomplete"
    assert not (tmp_path / "comparison.csv").exists()
