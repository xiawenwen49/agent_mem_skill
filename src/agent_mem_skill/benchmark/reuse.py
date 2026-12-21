"""校验历史基线并在新实验中恢复第二题写入前的分叉状态。"""

import json
from contextlib import chdir
from dataclasses import dataclass
from shutil import copytree

from .runner import BENCH, CodebaseAdaptationTask
from .recorder import Session
from ..memory.snapshot import contents
from ..memory.workspace import Workspace
from ..utils.metrics import aggregate, costs


@dataclass
class FixedBaseline:
    """仅供报告使用，不创建客户端或执行记忆写入。"""

    rows: list
    mode: str = "fixed"


def load_rows(source, metrics, mode, model, ids):
    """对照官方判题结果验证顺序、完整性和分叉写入行。"""
    trace = json.loads((source / mode / "benchmark_trace.json").read_text())
    indices = [0, 1] if mode == "shared" else list(range(2, 9))
    outcomes = trace["instance_outcomes"]
    if (
        trace["status"] != "completed"
        or trace["system"]["params"]["model"] != model
        or trace["system"]["params"]["mode"] != mode
        or [(o["instance_index"], o["instance_id"]) for o in outcomes]
        != [(i, ids[i]) for i in indices]
    ):
        raise ValueError(f"{mode} 的 benchmark 轨迹不完整或与当前任务不匹配")
    rows = [
        json.loads(line)
        for line in (metrics / mode / "metrics.jsonl").read_text().splitlines()
    ]
    # 固定组第 0 行是第二题的写入，不重复计分。
    expected = [(ids[i], False) for i in indices]
    if mode == "fixed":
        expected.insert(0, (ids[1], True))
    if [(r["instance_id"], r["fork_write_only"]) for r in rows] != expected:
        raise ValueError(f"{mode} 的指标缺失或顺序错误")
    for row in rows:
        if (
            row["errors"]
            or row.get("system_error")
            or row.get("eval_status") == "system_error"
            or row["read_version"] != "v0"
            or row["write_version"]
            != (None if mode == "shared" and row["instance_id"] == ids[1] else "v0")
        ):
            raise ValueError(f"{mode} 存在失败阶段或策略版本异常")
        # 旧实验没有额外校验轮次，只有进化组可能使用该预算。
        row.setdefault("validation_retry_tokens", 0)
        row.setdefault("validation_retries", 0)
        row.setdefault("reflection_steps", 0)
    for row, outcome in zip(rows[-len(outcomes) :], outcomes, strict=True):
        if any(row[key] != outcome[key] for key in ("reward", "success")):
            raise ValueError(f"{mode} 的指标与官方评分不一致")
    # 在投入新推理费用前确认旧指标可以正常汇总。
    aggregate(rows)
    costs(rows)
    return rows


def checkpoint(source, ids, skill):
    """优先加载共享检查点，旧版从首次反思的原始输入提取两题状态。"""
    path = source / "shared/fork.json"
    if path.exists():
        state = json.loads(path.read_text())
    else:
        # 原始轨迹保存的是请求压缩前的输入，只取分叉前数据，忽略旧提案和回复。
        legacy = source / "evolution/trajectories/reflection" / f"{ids[1]}.json"
        state = json.loads(json.loads(legacy.read_text())["messages"][1]["content"])
    previous, pending = state["previous"], state["current"]
    if (
        state["skills"] != skill
        or previous["write_skill"] != skill
        or not previous["write_committed"]
        or "write_operations" in pending
        or "write_skill" in pending
    ):
        raise ValueError("历史分叉状态不是第二题写入前的 v0")
    for issue, episode in zip(ids[:2], (previous, pending), strict=True):
        trajectory = episode["trajectory"]
        solver = json.loads(
            (source / "shared/trajectories/solver" / f"{issue}.json").read_text()
        )

        if (
            trajectory["instance_id"] != issue
            or episode["read_skill"] != skill
            or trajectory["result"] != solver["result"]
            or trajectory["messages"]
            != [m for m in solver["messages"] if m["role"] in ("assistant", "tool")]
            or not trajectory["messages"]
            or not trajectory["task"]
            or not trajectory["result"]
        ):
            raise ValueError("历史分叉轨迹与预热任务不匹配")
    bank = contents(Workspace(source / "shared/memory_bank"))
    if (
        bank != contents(Workspace(source / "shared/memory_snapshots" / ids[1]))
        or len(bank) != pending["file_count_before"]
        or sum(len(v.encode()) for v in bank.values())
        != pending["changes"]["size_bytes"]
    ):
        raise ValueError("共享记忆库与第二题写入前的快照不一致")
    return previous, pending


def restore_baseline(source, metrics, inputs, results, config):
    """启动模型前验证并复制共享和固定组，完全隔离新旧实验目录。"""
    old = json.loads((source / "config.json").read_text())
    for key in (
        "model",
        "schedule",
        "instance_indices",
        "temperature",
        "solver_max_attempts",
        "memory_input_tokens",
    ):
        if old[key] != config[key]:
            raise ValueError(f"历史实验配置不匹配: {key}")
    for side in ("read", "write"):
        name = f"skills/{side}.md"
        if (
            old["memory_steps"][side] != config["memory_steps"][side]
            or (source / "input" / name).read_bytes() != (inputs / name).read_bytes()
        ):
            raise ValueError(f"历史 {side} 预算或初始策略不同")
    # 仅加载本地官方任务顺序，不选择实例、不启动容器。
    with chdir(BENCH):
        task = CodebaseAdaptationTask(schedule="default")
        task.build_canonical_run_state()
        ids = [task.instances[i].instance_id for i in config["instance_indices"]]
    shared = Session(inputs, results, "shared", 0)
    shared.rows = load_rows(source, metrics, "shared", config["model"], ids)
    fixed = FixedBaseline(load_rows(source, metrics, "fixed", config["model"], ids))
    shared.previous, shared.pending = checkpoint(source, ids, shared.skills.current())
    for branch in (shared, fixed):
        folder = source / branch.mode
        # 独立复制文件，避免软链接把历史目录带入新实验。
        if folder.is_symlink() or any(path.is_symlink() for path in folder.rglob("*")):
            raise ValueError(f"{branch.mode} 包含符号链接，无法安全复制")
        copytree(folder, inputs.parent / branch.mode, dirs_exist_ok=True)
        target = results / branch.mode / "metrics.jsonl"
        target.parent.mkdir(exist_ok=True)
        target.write_text("".join(json.dumps(row) + "\n" for row in branch.rows))
    return shared, fixed
