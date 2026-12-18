"""从官方结果及 HTTP 日志汇总配对指标。"""

import csv
import json
from statistics import mean
from functools import cache
from pathlib import Path
import litellm
from tokenizers import Tokenizer


@cache
def tokenizer():
    """使用已安装的离线分词器统一估算摘要长度，避免下载模型。"""
    return Tokenizer.from_file(
        str(
            Path(litellm.__file__).parent
            / "litellm_core_utils/tokenizers/anthropic_tokenizer.json"
        )
    )


PHASES = ("solver", "read", "write", "reflect")


def record_metrics(logs, episode, fork, errors, metrics_path):
    """按实际 HTTP 请求计费，分叉处仅统计新增的记忆调用。"""
    usage = {
        phase: dict(
            calls=0,
            tokens=0,
            elapsed_ms=0,
            missing_usage=0,
            truncated=0,
            model_turns=0,
            tool_calls=0,
            missing_tool_calls=0,
        )
        for phase in PHASES
    }
    path = logs.root / "llm_requests" / f"{logs.issue}.jsonl"
    if path.exists():
        with path.open() as stream:
            for line in stream:
                call = json.loads(line)
                stats = usage[call["phase"]]
                stats["calls"] += 1
                # 一个模型轮次可以有多个工具调用，HTTP 重试不重复计算轮次。
                if call["attempt"] == 1:
                    stats["model_turns"] += 1
                stats["elapsed_ms"] += call["elapsed_ms"]
                stats["truncated"] += int(call["truncated"])
                response = call["response"]
                if isinstance(response, dict) and response.get("choices"):
                    tools = (response["choices"][0].get("message") or {}).get(
                        "tool_calls"
                    ) or []
                    stats["tool_calls"] += len(tools)
                    stats["missing_tool_calls"] += int(not tools)
                tokens = (
                    (response.get("usage") or {}).get("total_tokens")
                    if isinstance(response, dict)
                    else None
                )
                stats["tokens"] += tokens or 0
                stats["missing_usage"] += int(tokens is None)
    changes = episode["changes"]
    sources = [] if fork else episode["injected"]["sources"]
    # 对实际注入的整条消息计数，包含来源与前缀；分叉不重复计算。
    memory = logs.trajectory["messages"][1]["content"] if sources else ""
    row = dict(
        instance_id=logs.issue,
        fork_write_only=fork,
        read_version=episode["read_skill"]["version"],
        write_version=episode.get("write_skill", {}).get("version"),
        solver_retries=usage["solver"]["calls"] - usage["solver"]["model_turns"],
        memory_read_steps=usage["read"]["model_turns"],
        memory_write_steps=usage["write"]["model_turns"],
        memory_read_tokens=usage["read"]["tokens"],
        memory_write_tokens=usage["write"]["tokens"],
        reflection_tokens=usage["reflect"]["tokens"],
        memory_file_count=changes["file_count"],
        memory_size_bytes=changes["size_bytes"],
        memory_files_created=len(changes["created"]),
        memory_files_modified=len(changes["modified"]),
        memory_files_deleted=len(changes["deleted"]),
        injected_memory_tokens=len(tokenizer().encode(memory).ids) if memory else 0,
        source_count=len(sources),
        usage=usage,
        errors=errors,
    )
    if not fork:
        # 详细异常和原始响应仅留在 output，结果表只保留状态与指标。
        result = episode["trajectory"]["result"]
        row.update(
            {
                k: result[k]
                for k in (
                    "success",
                    "reward",
                    "regret",
                    "steps",
                    "eval_status",
                    "timed_out",
                )
                if k in result
            }
        )
        row["system_error"] = bool(result.get("system_error"))
    with metrics_path.open("a") as file:
        file.write(logs.encode(row) + "\n")
    return row


def aggregate(rows):
    """计算解题指标，分叉写入不重复计题。"""
    tasks = [r for r in rows if not r["fork_write_only"]]
    return dict(
        count=len(tasks),
        mean_reward=mean(r["reward"] for r in tasks),
        success_rate=mean(int(r["success"]) for r in tasks),
        average_steps=mean(r["steps"] for r in tasks),
        cumulative_regret=sum(r["regret"] for r in tasks),
    )


def costs(rows):
    """汇总四类调用的实测开销。"""
    return {
        phase: {
            key: sum(row["usage"][phase][key] for row in rows)
            for key in rows[0]["usage"][phase]
        }
        for phase in PHASES
    }


def report(root, shared, fixed, evolution):
    """只比较相同实例，并单列含共享预热的成绩。"""
    pairs = []
    for a, b in zip(fixed.rows[1:], evolution.rows[1:], strict=True):
        if a["instance_id"] != b["instance_id"]:
            raise ValueError("Unpaired results")
        row = {"instance_id": a["instance_id"]}
        for key in ("reward", "steps", "success"):
            row.update(
                {
                    f"fixed_{key}": a[key],
                    f"evolution_{key}": b[key],
                    f"delta_{key}": round(b[key] - a[key], 6),
                }
            )
        for name, item in (("fixed", a), ("evolution", b)):
            row.update(
                {
                    f"{name}_{key}": item[key]
                    for key in (
                        "read_version",
                        "write_version",
                        "memory_file_count",
                        "memory_size_bytes",
                        "memory_files_created",
                        "memory_files_modified",
                        "memory_files_deleted",
                        "source_count",
                        "memory_read_steps",
                        "memory_write_steps",
                        "memory_read_tokens",
                        "memory_write_tokens",
                        "injected_memory_tokens",
                        "reflection_tokens",
                    )
                }
            )
            row[f"{name}_tokens"] = sum(p["tokens"] for p in item["usage"].values())
        pairs.append(row)
    with (root / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    rows = shared.rows + fixed.rows + evolution.rows
    invalid = any(
        r["errors"] or r.get("system_error") or r.get("eval_status") == "system_error"
        for r in rows
    )
    deltas = [r["delta_reward"] for r in pairs]
    updates = len(evolution.skills.versions) - 1
    tested = len({r["read_version"] for r in evolution.rows[1:]} - {"v0"})
    summary = dict(
        status="incomplete" if invalid else "complete",
        paired_count=len(pairs),
        paired_reward_delta=mean(deltas),
        wins=sum(x > 0 for x in deltas),
        ties=deltas.count(0),
        losses=sum(x < 0 for x in deltas),
        skill_updates=updates,
        downstream_versions=tested,
        evolution_observed=bool(tested),
        actual_usage=costs(rows),
        total_tokens=sum(p["tokens"] for p in costs(rows).values()),
    )
    for branch in (fixed, evolution):
        summary[branch.mode] = dict(
            paired=aggregate(branch.rows),
            with_warmup=aggregate(shared.rows + branch.rows),
            usage_including_warmup=costs(shared.rows + branch.rows),
        )
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
