"""按发送前的请求估算 token，逐级缩短历史证据，保留当前工具协议。"""

import json
from copy import deepcopy
from ..utils.metrics import tokenizer


class ContextBudgetError(ValueError):
    """固定协议与保留的最小证据已超过输入预算。"""


def estimate(request):
    """按工具定义、完整消息和请求参数估算本地 token 数。"""
    text = json.dumps(request, ensure_ascii=False, separators=(",", ":"))
    return len(tokenizer().encode(text, add_special_tokens=False).ids)


def clip(text, limit):
    """保留长文本首尾，显式标记省略内容。"""
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + "[...]" + text[-half:]


def compact_episode(episode, limit, compact_actions):
    """压缩已结束任务的输出与文件片段，保留动作顺序、引用和官方判定。"""
    trajectory = episode.get("trajectory", {})
    messages = trajectory.get("messages", [])
    for index, message in enumerate(messages):
        if message["role"] == "tool" and index < len(messages) - 1:
            message["content"] = clip(message["content"], limit)
        if compact_actions and message["role"] == "assistant":
            for call in message.get("tool_calls", []):
                fn = call["function"]
                # 这是待反思的历史证据，不会重新执行。
                fn["arguments"] = clip(fn["arguments"], limit)
    for key in ("read_operations", "write_operations"):
        for entry in episode.get(key, []):
            obs = entry.get("observation")
            if isinstance(obs, list):
                # 检索结果保留命中文件，避免重复加载同一文件的全部摘录。
                if obs and isinstance(obs[0], dict):
                    entry["observation"] = {
                        "paths": list(dict.fromkeys(x.get("path") for x in obs)),
                        "matches": len(obs),
                        "preview": clip(json.dumps(obs, ensure_ascii=False), limit),
                    }
            elif isinstance(obs, dict) and isinstance(obs.get("content"), str):
                obs["content"] = clip(obs["content"], limit)
            args = entry.get("action", {}).get("args", {})
            for field in ("content", "old", "new", "memory"):
                if isinstance(args.get(field), str):
                    args[field] = clip(args[field], limit)
    if compact_actions:
        for key in ("read_skill", "write_skill"):
            if key in episode:
                episode[key] = {"version": episode[key]["version"]}
        if "injected" in episode:
            episode["injected"]["memory"] = clip(
                episode["injected"]["memory"], max(512, limit)
            )


def fit_request(request, data, encode, limit):
    """在请求副本上分级压缩，超限时保留可诊断的估算值。"""
    # 预留模板与分词器差异空间；计费仍以网关 usage 为准。
    target = int(limit * 0.9)
    count = estimate(request)
    if count <= target:
        return request, count, False

    for cap in (2048, 512, 128):
        payload = deepcopy(data)
        candidate = deepcopy(request)
        episodes = [payload[k] for k in ("previous", "current") if k in payload] or [
            payload
        ]
        for episode in episodes:
            compact_episode(episode, cap, cap <= 512)
        messages = candidate["messages"]
        messages[1]["content"] = encode(payload)
        # 只缩短当前会话的工具结果，不修改调用参数、ID 或 reasoning_content。
        if cap <= 512:
            for index, message in enumerate(messages):
                if message["role"] == "tool":
                    size = cap * 4 if index >= len(messages) - 2 else cap
                    text = message["content"]
                    if len(text) > size:
                        message["content"] = encode(
                            {"truncated": True, "preview": clip(text, size)}
                        )
        count = estimate(candidate)
        if count <= target:
            return candidate, count, True
    raise ContextBudgetError(
        f"Estimated {count} input tokens exceed safe budget {target} (limit {limit})"
    )
