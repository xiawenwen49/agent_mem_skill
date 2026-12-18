"""用两次小请求测试 Vectron 工具调用闭环，可能产生推理费用。"""

import os
from pathlib import Path
import sys
from getpass import getpass

import httpx
from dotenv import dotenv_values
from openai import OpenAI, OpenAIError

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from agent_mem_skill.agent.function_call import probe


def main():
    """只向指定的 Vectron 端点发送虚拟工具请求。"""
    config = {
        **dotenv_values(Path(__file__).with_name(".env"), interpolate=False),
        **os.environ,
    }
    key = (config.get("LLM_API_KEY") or "").strip()
    model = config.get("LLM_MODEL") or "DeepSeek/DeepSeek-V4.1-Flash-1017"
    if not key and sys.stdin.isatty():
        key = getpass("LLM_API_KEY（不回显）: ").strip()
    if not key:
        sys.exit("缺少 LLM_API_KEY，请在已导出变量的终端执行。")
    try:
        with OpenAI(
            base_url="https://api.vectron.meta-stone.com/v1",
            api_key=key,
            http_client=httpx.Client(trust_env=False),
            timeout=60,
            max_retries=0,
        ) as client:
            probe(client, model)
    except OpenAIError as exc:
        sys.exit(
            f"未验证通过：{type(exc).__name__}，HTTP {getattr(exc, 'status_code', None)}"
        )
    except (ValueError, IndexError, TypeError, AttributeError) as exc:
        sys.exit(f"未验证通过：响应结构异常 {type(exc).__name__}")
    except RuntimeError as exc:
        sys.exit(f"未验证通过：{exc}")
    print(f"PASS {model}：原生 tool_calls、参数和工具结果回传均通过。")


if __name__ == "__main__":
    main()
