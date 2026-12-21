"""在 CLBench 同步官方判定后完成延迟反思和记忆写入。"""

from copy import deepcopy
from openai import OpenAIError
from src.trace_storage import TraceRecorder
from ..memory.bank import MemoryBank
from ..agent.memory_agent import MemoryAgent
from ..memory.snapshot import contents, snapshot
from ..memory.skill_library import SkillLibrary
from ..evolution.reflector import Reflector
from ..agent.model import MemoryModel
from ..utils.metrics import record_metrics


class RunRecorder(TraceRecorder):
    def sync_instance_outcomes(self, outcomes):
        """按实例去重，避免最终汇总时重复写入。"""
        changed = super().sync_instance_outcomes(outcomes)
        for outcome in changed:
            if outcome.instance_id in self.completed:
                continue
            self.logs.finish(outcome)
            self.completed.add(outcome.instance_id)
            if self.session:
                self.session.finish(self.logs.trajectory)
        return changed


class Session:
    def __init__(self, inputs, results, mode, count, shared=None):
        """分叉时只复制实验数据，不共享客户端、日志或可变状态。"""
        self.mode = mode
        self.metrics_path = results / mode / "metrics.jsonl"
        self.metrics_path.parent.mkdir()
        self.remaining = count
        self.bank = MemoryBank(
            inputs.parent / mode / "memory_bank", shared.bank if shared else None
        )
        self.skills = (
            deepcopy(shared.skills) if shared else SkillLibrary(inputs / "skills")
        )
        self.previous = deepcopy(shared.previous) if shared else None
        self.pending = deepcopy(shared.pending) if shared else None
        self.prompt = (inputs / "prompts/reflection.md").read_text()
        self.rows = []
        self.errors = []

    def bind(self, model, logs, settings):
        """连接分支专用的模型、轨迹和记忆工具。"""
        self.logs = logs
        logs.solver_folder = "trajectories/solver"
        ask = MemoryModel(model, logs, settings["memory_input_tokens"]).ask
        self.agent = MemoryAgent(ask, logs, settings["memory_steps"])
        self.reflector = Reflector(self.agent, self.prompt, settings["evolution"])
        self.skills.save(logs)
        if self.pending:
            # 第二题已经解完，两个分支分别执行各自的整理策略。
            logs.begin(self.pending["trajectory"]["instance_id"])
            self.process(self.pending, fork=True)
            self.pending = None

    def attempt(self, phase, fn, fallback):
        """记忆调用失败时保留可运行状态，并将异常计入实验报告。"""
        try:
            return fn()
        except (ValueError, OpenAIError, IndexError, TypeError) as exc:
            print(
                f"[{self.logs.issue}] {phase} failed: {type(exc).__name__}", flush=True
            )
            self.errors.append(
                dict(phase=phase, error=type(exc).__name__, issue=self.logs.issue)
            )
            return fallback

    def begin(self, issue):
        """让只读代理自行探索目录，求解器只看到最终摘要和引用。"""
        view = self.bank.view()
        skill = self.skills.current()
        operations = []
        recalled = self.attempt(
            "read",
            lambda: self.agent.read(self.problems[issue], skill, view, operations),
            dict(memory="", sources=[]),
        )
        self.current = dict(
            read_operations=operations,
            injected=recalled,
            read_skill=deepcopy(skill),
            file_count_before=len(view.files()),
        )
        return recalled

    def finish(self, trajectory):
        """收到分数后绑定轨迹，在第二题写入前暂停共享阶段。"""
        self.remaining -= 1
        # 仅清理发给记忆/反思模型的副本，原始 messages 与 benchmark trace 保持完整。
        evidence = deepcopy(trajectory)
        evidence["task"] = self.problems[trajectory["instance_id"]]
        evidence["messages"] = [
            m for m in evidence["messages"] if m["role"] in ("assistant", "tool")
        ]
        self.current["trajectory"] = evidence
        if self.mode == "shared" and not self.remaining:
            self.pending = self.current
            self.save(self.current, False, contents(self.bank.view()))
        else:
            self.process(self.current, False)

    def process(self, episode, fork):
        """先评估上一次写入的下游效果，再以最新策略写入本题。"""
        trajectory = episode["trajectory"]
        issue = trajectory["instance_id"]
        version = self.skills.current()
        if self.previous and self.mode == "evolution":
            last = self.previous["trajectory"]["instance_id"]
            proposal = self.attempt(
                "reflect",
                lambda: self.reflector.reflect(
                    self.previous, episode, version, self.bank.view()
                ),
                None,
            )
            if proposal:
                self.skills.commit(proposal, last, issue, not self.remaining)
            stats = self.reflector.stats
            active = self.skills.current()
            # 以实际生效的版本区分保留与更新，失败回退单独统计。
            episode["reflection"] = dict(
                decision="fallback"
                if proposal is None
                else "update"
                if active["version"] != version["version"]
                else "keep",
                validation_errors=len(stats["failures"]),
                read_skill_chars=len(active["read"]),
                write_skill_chars=len(active["write"]),
            )
            self.logs.dump(
                f"reflections/{issue}.json",
                dict(
                    **stats,
                    outcome=episode["reflection"],
                    previous=last,
                    current=issue,
                    before=version["version"],
                    after=self.skills.current()["version"],
                    proposal=proposal.model_dump() if proposal else None,
                    errors=list(self.errors),
                ),
            )
        skill = self.skills.current()
        self.skills.save(self.logs)
        before = contents(self.bank.view())
        operations = []

        def write():
            """代理未正常提交时让异常穿过事务边界以触发回滚。"""
            with self.bank.transaction() as workspace:
                return self.agent.write(
                    trajectory, episode["injected"], skill, workspace, operations
                )

        committed = self.attempt("write", write, False)
        episode.update(
            write_operations=operations,
            write_committed=committed,
            write_skill=deepcopy(skill),
        )
        self.save(episode, fork, before)
        self.previous = episode

    def save(self, episode, fork, before):
        """保存真实提交的目录快照和差异，留给下一轮反思。"""
        episode["changes"] = snapshot(self.logs, self.bank, before)
        row = record_metrics(self.logs, episode, fork, self.errors, self.metrics_path)
        self.rows.append(row)
        self.errors = []
