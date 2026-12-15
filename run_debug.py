"""在本项目中运行 .venv/bin/python run_debug.py --count 2。"""

import os
import sys
import argparse
import json
from datetime import datetime
from pathlib import Path

from dotenv import dotenv_values
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent


def read_config(path):
    return {**dotenv_values(path, interpolate=False), **os.environ}


CONFIG = read_config(ROOT / ".env")
os.environ.setdefault("MSWEA_GLOBAL_CONFIG_DIR", str(ROOT / ".tools/mini-swe-agent"))
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
BENCH = Path(CONFIG.get("CLBENCH_ROOT", "/data/xww/continual-learning-bench")).resolve()
sys.path.insert(0, str(BENCH))

import litellm
from agent_logs import AgentLogs
from my_agent import MyAgent
from src.interface import run_task
from src.tasks.codebase_adaptation.task import CodebaseAdaptationTask
from src.trace_storage import TraceRecorder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, choices=range(1, 20), default=2)
    parser.add_argument(
        "--model", default=CONFIG.get("LLM_MODEL"), help="临时覆盖 .env 中的 LLM_MODEL"
    )
    args = parser.parse_args()
    args.model = (args.model or "").strip()
    base_url = (CONFIG.get("LLM_BASE_URL") or "").strip()
    api_key = (CONFIG.get("LLM_API_KEY") or "").strip()
    if not (base_url and api_key and args.model):
        parser.error(
            "请在项目 .env 填写 LLM_BASE_URL、LLM_API_KEY 和 LLM_MODEL，参考 .env.example"
        )
    url = urlsplit(base_url)
    if (
        url.scheme not in {"http", "https"}
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or url.path.rstrip("/").endswith("/chat/completions")
    ):
        parser.error("LLM_BASE_URL 应为 API 根地址，例如 http://127.0.0.1:8000/v1")
    litellm.suppress_debug_info = True  # 自定义模型可能没有公开定价。
    os.chdir(BENCH)  # 官方 schedule 使用相对数据路径。
    task = CodebaseAdaptationTask(schedule="default")
    task.build_canonical_run_state()
    indices = list(range(args.count))
    task.select_run_instances(indices)
    prefix = "mock" if args.model == "mock" else "debug"
    path = (
        ROOT
        / "results/codebase_adaptation"
        / datetime.now().strftime(f"{prefix}_%Y%m%d_%H%M%S_%f.json")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    logs = AgentLogs(path.with_suffix(""), args.model, api_key)
    agent = MyAgent(args.model, base_url=base_url, api_key=api_key, logs=logs)

    class RunRecorder(TraceRecorder):
        def sync_instance_outcomes(self, outcomes):
            changed = super().sync_instance_outcomes(outcomes)
            for outcome in changed:
                logs.finish(outcome)
            return changed

    recorder = RunRecorder(
        system_name=agent.name,
        task_name="codebase_adaptation",
        system_params={"model": args.model},
        task_params={"schedule": "default", "indices": indices},
        task_brief=task.get_agent_brief(),
        live_trace_path=path,
    )
    print("Trace:", path.resolve(), flush=True)
    print("Agent logs:", logs.root, flush=True)
    with agent.model.client:
        result = run_task(
            task,
            agent,
            trace_recorder=recorder,
            initial_query=task.build_current_query(),
        )
    payload = recorder.finalize(result)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("score", result.score, "success_rate", result.metrics.get("success_rate"))
    return path


if __name__ == "__main__":
    main()
