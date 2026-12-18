"""在本项目中运行 .venv/bin/python run_debug.py --count 2。"""

import os
import sys
import argparse
import subprocess
from datetime import datetime
from pathlib import Path

from dotenv import dotenv_values
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[3]


def read_config(path):
    """读取项目配置，终端变量优先。"""
    return {**dotenv_values(path, interpolate=False), **os.environ}


CONFIG = read_config(ROOT / ".env")
os.environ.setdefault("MSWEA_GLOBAL_CONFIG_DIR", str(ROOT / ".tools/mini-swe-agent"))
os.environ["MSWEA_DOCKER_EXECUTABLE"] = str(ROOT / "scripts/docker_local.sh")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
BENCH = Path(CONFIG.get("CLBENCH_ROOT", "/data/xww/continual-learning-bench")).resolve()
sys.path.insert(0, str(BENCH))

# 先配置外部 benchmark 路径和本地 Docker 启动器，再加载依赖。
import litellm  # noqa: E402
from ..utils.logs import AgentLogs  # noqa: E402
from ..agent.solver import MyAgent  # noqa: E402
from src.interface import run_task  # noqa: E402
from src.tasks.codebase_adaptation.task import CodebaseAdaptationTask  # noqa: E402
from .recorder import RunRecorder  # noqa: E402


def credentials(parser, model):
    """加载凭证，避免把密钥写入实验配置。"""
    model = (model or "").strip()
    base_url = (CONFIG.get("LLM_BASE_URL") or "").strip()
    api_key = (CONFIG.get("LLM_API_KEY") or "").strip()
    if not (base_url and api_key and model):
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
    return dict(model=model, base_url=base_url, api_key=api_key)


def check_image(image):
    """仅检查本地镜像，缺失或无权限时直接停止。"""
    if subprocess.run(
        ["docker", "image", "inspect", image], stdout=subprocess.DEVNULL
    ).returncode:
        raise RuntimeError(
            f"无法访问本地镜像 {image}，请检查 Docker 权限与镜像。不会自动拉取。"
        )


def run(indices, path, auth, session=None, settings=None):
    """每个阶段独立启动官方任务，完成后恢复原工作目录。"""
    logs = AgentLogs(
        path.parent if session else path.with_suffix(""), auth["model"], auth["api_key"]
    )
    settings = settings or {}
    agent = MyAgent(
        **auth,
        logs=logs,
        session=session,
        temperature=settings.get("temperature", 0),
        max_attempts=settings.get("solver_max_attempts", 3),
    )
    cwd = Path.cwd()
    task = None
    try:
        os.chdir(BENCH)
        task = CodebaseAdaptationTask(schedule="default")
        task.build_canonical_run_state()
        images = {task.instances[i].image_name for i in indices}
        if session and images != {"pgasawa2/continual-learning-bench:tablib"}:
            raise ValueError("Experiment requires Tablib")
        for image in images:
            check_image(image)
        if session:
            # 只把当前题的原始问题交给记忆代理，避免 Solver 的 Bash 输出规范混入。
            session.problems = {
                task.instances[i].instance_id: dict(
                    repo=task.instances[i].repo,
                    problem_statement=task.instances[i].problem_statement,
                )
                for i in indices
            }
            session.bind(agent.model, logs, settings)
        task.select_run_instances(indices)
        recorder = RunRecorder(
            system_name=agent.name,
            task_name="codebase_adaptation",
            system_params={
                "model": auth["model"],
                "mode": session.mode if session else "debug",
            },
            task_params={"schedule": "default", "indices": indices},
            task_brief=task.get_agent_brief(),
            live_trace_path=path,
        )
        recorder.logs, recorder.session, recorder.completed = logs, session, set()
        print("Trace:", path, flush=True)
        result = run_task(
            task,
            agent,
            trace_recorder=recorder,
            initial_query=task.build_current_query(),
        )
        logs.dump(path, recorder.finalize(result))
        print("score", result.score, "success_rate", result.metrics.get("success_rate"))
        if len(recorder.completed) != len(indices):
            raise RuntimeError("Incomplete benchmark phase")
        return path
    finally:
        os.chdir(cwd)
        agent.model.client.close()
        if task:
            task._cleanup_container()


def main():
    """保留原先的简易记忆调试入口。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, choices=range(1, 20), default=2)
    parser.add_argument("--model", default=CONFIG.get("LLM_MODEL"))
    args = parser.parse_args()
    path = (
        ROOT / "output/debug" / datetime.now().strftime("debug_%Y%m%d_%H%M%S_%f.json")
    )
    return run(list(range(args.count)), path, credentials(parser, args.model))
