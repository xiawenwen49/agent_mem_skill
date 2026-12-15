"""列出 Vectron 模型。可选 --chat 模型ID 验证推理权限。"""

import argparse
import os
import sys
from getpass import getpass

import httpx

BASE_URL = "https://api.vectron.meta-stone.com/v1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--chat", metavar="MODEL", help="额外发送一次简短请求，可能计费"
    )
    args = parser.parse_args()
    key = os.getenv("LLM_API_KEY", "").strip()
    if not key and sys.stdin.isatty():
        key = getpass("输入 LLM_API_KEY（不回显）: ").strip()
    if not key or not key.isascii() or any(c.isspace() for c in key):
        parser.error("请提供原始 API Key，不要包含 Bearer 前缀或空格。")

    with httpx.Client(
        base_url=BASE_URL,
        headers={"Authorization": f"Bearer {key}"},
        timeout=20,
        trust_env=False,
    ) as client:
        endpoint = "/models"
        try:
            response = client.get(endpoint).raise_for_status()
            models = sorted(item["id"] for item in response.json()["data"])
            print(f"GET {BASE_URL}{endpoint} 成功，共 {len(models)} 个模型")
            for model in models:
                print(model)
            if args.chat:
                endpoint = "/chat/completions"
                response = client.post(
                    endpoint,
                    json={
                        "model": args.chat,
                        "messages": [{"role": "user", "content": "Reply only OK."}],
                        "max_tokens": 16,
                    },
                ).raise_for_status()
                if not response.json()["choices"]:
                    raise ValueError
                print(f"模型 {args.chat} 的聊天请求成功。")
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            reason = {
                401: "服务拒绝了 API Key，请核对密钥和服务地址。",
                403: "访问被拒绝，请检查接口或模型权限。",
                404: "找不到接口或模型。",
                429: "请求受限，请检查频率或额度。",
            }.get(code, "请求失败。")
            sys.exit(f"{endpoint} HTTP {code}，{reason}")
        except httpx.RequestError as exc:
            sys.exit(f"{endpoint} 直连失败（{type(exc).__name__}），请检查网络。")
        except (KeyError, TypeError, ValueError):
            sys.exit(f"{endpoint} 响应不符合 OpenAI 兼容格式。")


if __name__ == "__main__":
    main()
