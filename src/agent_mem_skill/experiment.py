"""共享两题预热，按同一官方序列对照两种策略。"""

import argparse
import json
import os
import re
from datetime import datetime
from .benchmark.runner import ROOT, CONFIG, run, credentials
from .benchmark.recorder import Session
from .benchmark.reuse import restore_baseline
from .utils.logs import AgentLogs
from .utils.metrics import report, execution_status


def experiment(auth, settings, project_root, reuse_from=None):
    """运行共享前缀和两个相互独立的分支。"""
    indices = settings["instance_indices"]
    if settings["schedule"] != "default" or indices != list(range(9)):
        raise ValueError("Expected the default nine Tablib tasks")
    # 优先复用启动脚本的 ID，直接运行 Python 时才生成时间戳。
    run_id = os.environ.get("RUN_ID") or datetime.now().strftime(
        "experiment_%Y%m%d_%H%M%S_%f"
    )
    # 环境变量用于拼接目录，禁止绝对路径及跨目录访问。
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("RUN_ID 只能包含英文字母、数字、下划线和连字符")
    if reuse_from is not None and (
        not re.fullmatch(r"[A-Za-z0-9_-]+", reuse_from) or reuse_from == run_id
    ):
        raise ValueError("--reuse-from 需要一个不同于新实验的历史实验目录名")
    root = project_root / "output" / run_id
    results = project_root / "results" / run_id
    for directory in (root, results):
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    config = dict(**settings, model=auth["model"], reuse_from=reuse_from)
    (root / "config.json").write_text(json.dumps(config, indent=2))
    sessions = []
    execution_status(results, sessions)
    print("Output:", root, flush=True)
    print("Results:", results, flush=True)
    # 快照固定所有输入提示词，长时间实验中修改原文件不会影响另一组。
    try:
        inputs = root / "input"
        for name in (
            "skills/read.md",
            "skills/write.md",
            "prompts/reflection.md",
        ):
            target = inputs / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / "input" / name).read_bytes())
        if reuse_from:
            print(f"正在校验历史 shared 和 fixed，来源 {reuse_from}", flush=True)
            try:
                shared, fixed = restore_baseline(
                    root.parent / reuse_from,
                    results.parent / reuse_from,
                    inputs,
                    results,
                    config,
                )
            except (OSError, KeyError, IndexError, TypeError, ValueError) as exc:
                raise ValueError(f"无法复用 {reuse_from}，已停止运行。{exc}") from exc
            sessions.extend([shared, fixed])
            print(
                "已复用 shared 和 fixed，从第 2 题反思开始，仅重新解第 3 至 9 题。",
                flush=True,
            )
            modes = ("evolution",)
        else:
            shared = Session(inputs, results, "shared", 2)
            sessions.append(shared)
            run(
                indices[:2],
                root / "shared/benchmark_trace.json",
                auth,
                shared,
                settings,
            )
            modes = ("fixed", "evolution")
        # 保存原始分叉点，之后复用无需读取旧进化分支。
        AgentLogs(root / "shared", auth["model"], auth["api_key"]).dump(
            "fork.json",
            dict(
                previous=shared.previous,
                current=shared.pending,
                skills=shared.skills.current(),
            ),
        )
        for mode in modes:
            # 始终从同一预热检查点复制，禁止从固定组继承状态。
            branch = Session(inputs, results, mode, len(indices) - 2, shared)
            sessions.append(branch)
            run(
                indices[2:],
                root / mode / "benchmark_trace.json",
                auth,
                branch,
                settings,
            )
        summary = report(results, *sessions, reuse_from=reuse_from)
    except (Exception, KeyboardInterrupt) as exc:
        execution_status(results, sessions, exc)
        raise
    print(json.dumps(summary, indent=2))
    return summary


def main():
    """从项目配置读取模型与实验参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=CONFIG.get("LLM_MODEL"))
    parser.add_argument(
        "--reuse-from",
        metavar="RUN_ID",
        help="复用历史 shared 和 fixed，仅运行 evolution",
    )
    args = parser.parse_args()
    settings = json.loads((ROOT / "config/experiment.json").read_text())
    summary = experiment(
        credentials(parser, args.model), settings, ROOT, args.reuse_from
    )
    if summary["status"] != "complete":
        if summary["status"] == "completed_with_errors":
            print("实验已跑完，部分阶段失败，详见 results 下本次实验的 errors.json")
            raise SystemExit(2)
        raise SystemExit("实验未完成，详见本次实验日志和 errors.json")


if __name__ == "__main__":
    main()
