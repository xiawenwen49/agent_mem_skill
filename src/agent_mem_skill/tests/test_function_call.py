"""使用真实 SDK 和模拟 HTTP 验证两轮网关探测。"""

import json
import httpx
import pytest
from openai import OpenAI
from agent_mem_skill.agent.function_call import probe


@pytest.mark.parametrize("mode", ["ok", "text", "lost_result"])
def test_probe(mode):
    """只有结构化调用且工具结果成功回传才能通过。"""

    def serve(request):
        """校验工具定义、调用标识和推理字段的回传。"""
        payload = json.loads(request.content)
        assert payload["tools"][0]["function"]["name"] == "lookup_code"
        messages = payload["messages"]
        if len(messages) == 1:
            reply = dict(
                role="assistant",
                content=None,
                reasoning_content="mock",
                tool_calls=[
                    dict(
                        id="demo_id",
                        type="function",
                        function=dict(name="lookup_code", arguments='{"label":"demo"}'),
                    )
                ],
            )
            if mode == "text":
                reply = dict(role="assistant", content='{"tool":"lookup_code"}')
        else:
            assert messages[1]["reasoning_content"] == "mock"
            assert (
                messages[2]["role"] == "tool"
                and messages[2]["tool_call_id"] == "demo_id"
            )
            reply = dict(
                role="assistant",
                content=messages[2]["content"] if mode == "ok" else "not found",
            )
        return httpx.Response(
            200,
            json=dict(
                id="mock",
                model="mock",
                object="chat.completion",
                created=1,
                choices=[dict(index=0, message=reply, finish_reason="stop")],
            ),
        )

    with OpenAI(
        api_key="mock",
        base_url="http://localhost/v1",
        http_client=httpx.Client(transport=httpx.MockTransport(serve)),
    ) as client:
        if mode == "ok":
            probe(client, "mock")
        else:
            with pytest.raises(RuntimeError):
                probe(client, "mock")


def test_native_recovery(tmp_path):
    """拒绝文本伪调用，逐一回传批量调用的结果，允许修复参数。"""
    from agent_mem_skill.agent.memory_agent import MemoryAgent
    from agent_mem_skill.memory.bank import MemoryBank
    from agent_mem_skill.utils.logs import AgentLogs

    bank = MemoryBank(tmp_path / "bank")
    logs = AgentLogs(tmp_path / "logs", "mock", "mock-key")
    logs.begin("instance")

    def call(identifier, name, args):
        """创建原生工具请求。"""
        return dict(
            id=identifier, type="function", function=dict(name=name, arguments=args)
        )

    def ask(phase, system, data, functions, history):
        """先发文本和错误参数，再使用两个文件工具并提交。"""
        if history:
            assert "turns left" in history[-1]["content"]
            history = history[:-1]
        if logs.memory_step == 1:
            return dict(
                role="assistant",
                content='{"tool":"delete_file","args":{"path":"note"}}',
            )
        if logs.memory_step == 2:
            assert history[-1]["role"] == "user"
            return dict(
                role="assistant", tool_calls=[call("bad", "write_file", "{bad")]
            )
        if logs.memory_step == 3:
            assert history[-1]["tool_call_id"] == "bad" and "error" in json.loads(
                history[-1]["content"]
            )
            return dict(
                role="assistant",
                tool_calls=[
                    call("write", "write_file", '{"path":"note","content":"ok"}'),
                    call("check", "read_file", '{"path":"note"}'),
                ],
            )
        assert [m["tool_call_id"] for m in history[-2:]] == ["write", "check"]
        assert json.loads(history[-1]["content"])["content"] == "ok"
        return dict(role="assistant", tool_calls=[call("end", "finish", "{}")])

    agent = MemoryAgent(ask, logs, {"write": 4})
    with bank.transaction() as workspace:
        assert agent.write({}, {}, {"write": "write"}, workspace, [])
    assert bank.view().read("note")["content"] == "ok"
