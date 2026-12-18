"""共享两题预热，按同一官方序列对照两种策略。"""

import argparse
import json
import os
import re
from datetime import datetime
from .benchmark.runner import ROOT, CONFIG, run, credentials
from .benchmark.recorder import Session
from .utils.metrics import report


def experiment(auth, settings, project_root):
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
    root = project_root / "output" / run_id
    results = project_root / "results" / run_id
    for directory in (root, results):
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    (root / "config.json").write_text(
        json.dumps(dict(**settings, model=auth["model"]), indent=2)
    )
    (results / "summary.json").write_text('{"status":"incomplete"}')
    print("Output:", root, flush=True)
    print("Results:", results, flush=True)
    # 快照固定所有输入提示词，长时间实验中修改原文件不会影响另一组。
    inputs = root / "input"
    for name in ("skills/read.md", "skills/write.md", "prompts/reflection.md"):
        target = inputs / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / "input" / name).read_bytes())
    shared = Session(inputs, results, "shared", 2)
    run(indices[:2], root / "shared/benchmark_trace.json", auth, shared, settings)
    branches = []
    for mode in ("fixed", "evolution"):
        # 始终从同一预热检查点复制，禁止从固定组继承状态。
        branch = Session(inputs, results, mode, len(indices) - 2, shared)
        run(indices[2:], root / mode / "benchmark_trace.json", auth, branch, settings)
        branches.append(branch)
    summary = report(results, shared, *branches)
    print(json.dumps(summary, indent=2))
    return summary


def main():
    """从项目配置读取模型与实验参数。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=CONFIG.get("LLM_MODEL"))
    args = parser.parse_args()
    settings = json.loads((ROOT / "config/experiment.json").read_text())
    summary = experiment(credentials(parser, args.model), settings, ROOT)
    if summary["status"] != "complete":
        raise SystemExit("实验含错误，详见 metrics.jsonl")


if __name__ == "__main__":
    main()
