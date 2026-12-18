# Agent Memory Skill Evolution

基于 mini-swe-agent 和 CLBench 的 Tablib 在线配对实验。Solver 使用相同模型与解题指令。固定组与进化组分别维护记忆库，只有进化组可以更新读写策略。

## 启动

在项目根目录使用现有的 `.venv`。本机需要可访问 Docker、已有镜像 `pgasawa2/continual-learning-bench:tablib` 以及默认位于 `/data/xww/continual-learning-bench` 的 benchmark 和数据。可用 `CLBENCH_ROOT` 覆盖路径。启动器仅检查本地镜像，运行容器时使用 `--pull=never` 和 `--network=none`。

在项目 `.env` 中填写 `LLM_BASE_URL` 和 `LLM_MODEL`。终端环境变量优先。已导出 `LLM_API_KEY` 时直接运行最后一行即可。下面的密钥输入方式适用于 zsh。

```bash
read -rs 'LLM_API_KEY?API Key: '
export LLM_API_KEY
bash scripts/run_experiment.sh
```

启动脚本生成一次微秒级 `RUN_ID`，例如 `experiment_20261217_180000_123456`。终端进度和错误实时保存到 `output/log/<RUN_ID>.log`，轨迹和结果分别写入 `output/<RUN_ID>/` 和 `results/<RUN_ID>/`。直接运行 Python 时，未设置或留空的 `RUN_ID` 会自动生成。

可以先用 `.venv/bin/python check_function_call.py` 单独检查 Vectron 网关。脚本固定使用 Vectron 地址和项目模型，发送两次可能计费的短请求，验证原生工具调用与工具结果回传。该检查不会启动 Docker 或完整实验。

完整实验会调用真实模型，产生推理费用。可用 `--model` 临时覆盖模型。配置见 `config/experiment.json`，默认温度为 0，需服务端支持。记忆调用的输入预算由 `memory_input_tokens` 控制，默认 32,768 token，预留 10% 给模板与估算差异。程序用 LiteLLM 自带的离线 Anthropic 分词器估算完整请求，计费以网关 usage 为准。超过目标时先压缩两题的历史工具输出与搜索片段，再缩短历史动作和本轮工具结果。原始轨迹、当前调用 ID 和推理字段保持完整。请求日志中的 `estimated_input_tokens` 与 `truncated` 可用于核对压缩效果。最小输入仍超限时，轨迹会记录 `ContextBudgetError` 及预算详情。

```bash
# 离线测试，模拟 API、Docker 和判题
bash scripts/run_tests.sh -q

# 原简易命令记忆调试，会实际调用模型和 Docker
bash scripts/run_debug.sh --count 1
```

## 实验顺序

1. 共享第 1、2 题。第一题完成后用 v0 写入，第二题开始时检索，评分后暂缓写入。
2. 两组复制共享状态。固定组用 v0 写第二题。进化组结合第一、二题的完整轨迹、实际记忆读写和官方结果反思，随后使用当前版本写第二题。
3. 固定组按顺序完成第 3 至 9 题，进化组再按同一顺序完成。两组共 16 次解题。进化组每题结束时对相邻两轮反思一次，允许保留、修改一侧或同时修改两侧。末题后新建的版本没有后续验证。
4. 原始策略在 `input/skills/`，反思指令在 `input/prompts/`。每次启动都会保存输入快照。

## Solver 决策和重试

Solver 通过原生 `execute_bash` 提交单步动作。模型每次只能提交一个工具调用，CLBench 负责实际执行、判题与计分。纯文本 DSML、多调用、无效参数和空命令都不会执行。

`config/experiment.json` 中的 `solver_max_attempts` 默认是 3，包含首次请求。格式错误会带纠正提示重新请求，连接异常、超时、HTTP 408/409/429 和 5xx 会退避重试。重试不重复执行命令，也不额外占用 benchmark 步数。401、403 等非暂时性错误会直接中止。重试耗尽时 CLBench 将当前题标记为 `system_error` 并计零分，后续题继续，最终实验标为 `incomplete`。

每步的 HTTP 尝试见 `llm_requests/` 中的 `step` 与 `attempt`，失败原因见 Solver 轨迹的 `solver_failures`。逐题指标的 `solver_retries` 统计追加请求数。

## 文件式 Memory Agent

每组有一个真实目录 `memory_bank/`，通过虚拟路径 `/memory_bank/` 暴露给代理。首次运行目录为空。Agent 自行设计子目录、文本格式、索引与整理规则。文件工具由 Python 执行。读、写、反思均要求 Chat Completions 原生 Function Calling 支持，使用 `tools`、`tool_calls` 和 `role=tool`。同一会话回传服务端提供的 `reasoning_content`。记忆代理只接收原始问题、执行证据和评分，不接收 Solver 专属输出指令。Solver 的 Bash 仍由 benchmark 独立执行。

- 固定执行协议由系统提供，Skill 仅作为用户层策略数据。每轮提醒剩余预算，最后一轮仅授权 `finish` 并通过 `tool_choice` 指定该函数。网关返回 400 或 422 时改用仅提供 `finish` 的 auto 请求。若模型仍未提交合法参数，保留失败状态和写入回滚。
- Read 和 Reflection 只能用 `list_files`、`read_file`、`search`。Read 提交摘要和实际读过或搜索命中的文件路径，允许不注入。Reflection 能查看本题写入前的记忆库，结合相邻两题轨迹和实际文件操作决定保留或更新 Skill。
- Write 另外支持 `write_file`、`edit_file`、`move_file`、`delete_file`。父目录自动创建。修改先落到临时副本，只有合法 `finish` 才提交。超步或模型异常会丢弃本次修改。
- `config/experiment.json` 的 `memory_steps` 控制每次读、写、反思的步数上限，默认分别为 8、12、6，包含 finish。每步为一轮模型请求，可以返回多个工具调用，按返回顺序执行并按 ID 回传结果。finish 必须单独调用。纯文本中的伪调用不会执行，缺少工具调用或参数错误时允许在剩余预算内纠正。每一步都要请求模型，成本随工具调用次数增长。
- `trajectories/` 下的 `solver/`、`memory_read/`、`memory_write/`、`reflection/` 保存按实例拆分的消息。实际请求和响应在 `llm_requests/`。用 `memory_snapshots/<instance_id>/` 查看当时文件，`memory_diffs/<instance_id>.json` 查看提交的差异。共享第 2 题快照为写入前状态，分支第 2 题快照为各自写入后状态。
- `skill_library/v*/read.md`、`write.md` 和 `history.jsonl` 保存策略及演化历史。第 2 题的 Solver 和 Read 轨迹在 shared，Write 轨迹在两个分支，Reflection 轨迹只在 evolution。

## 如何看结果

每次实验生成同一个 `experiment_时间戳` 目录名，分别用于两类文件。启动时终端会打印两个路径。

- `results/experiment_时间戳/` 保存轻量结果。先看 `summary.json` 和 `comparison.csv`，再看各阶段的 `shared/metrics.jsonl`、`fixed/metrics.jsonl` 和 `evolution/metrics.jsonl`。
- `output/experiment_时间戳/` 保存配置、输入快照和完整运行记录。按阶段和 `instance_id` 定位原始轨迹。单独调试仍写入 `output/debug/`。历史文件保持原位。

### 指标说明

- `status` 应为 complete。调用失败时查各目录的 `metrics.jsonl` 和 `llm_requests/`。记忆调用失败时分别退回空读取、跳过写入或保持旧策略，并标记 incomplete。中断时保留已有文件，重新启动会新建实验。
- `paired_reward_delta` 是第 3 至 9 题进化组减固定组的平均 reward。正数表示本次配对得分更高。结合 `wins/ties/losses` 和 `comparison.csv` 看具体题目，步数差为负表示进化组用步更少。七题单次配对仅用于探索。
- `skill_updates` 包含末题生成的版本，`downstream_versions` 只统计后续题使用的新版。检查 `evolution_observed`，确认实验实际发生过可观察的策略变化。
- `paired` 为 7 题，`with_warmup` 为含共享前缀的 9 题。三份官方 trace 分别是 2、7、7 题。两个分支首行 `fork_write_only=true` 只记录第 2 题分叉后的额外调用，不重复计分。
- `actual_usage` 按 solver、read、write、reflect 统计实际 HTTP 次数、耗时和 token，共享部分只统计一次。服务未返回用量的请求记入 missing_usage，汇总 token 仅含已知值。官方 trace 的模型用量仅覆盖 solver。每个阶段还记录 `model_turns`、`tool_calls` 和 `missing_tool_calls`，用于区分模型轮数、调用数量和未返回原生调用的响应数量。
- 在对应实验的 `output` 目录下，进入 `shared/`、`fixed/`、`evolution/` 下查看 `benchmark_trace.json`、`trajectories/`、`llm_requests/`、`memory_bank/` 和 `skill_library/`。反思证据与修改理由在 `evolution/reflections/`。同名文件在分叉后可能有不同内容。
- 数字结果包括读写步数、各阶段 token、文件数量、字节数、增删改数量和引用来源数。重命名按删旧文件和新建文件统计。`injected_memory_tokens` 使用本地 LiteLLM 附带的 Anthropic 分词器估算整条注入消息，可能与实际模型不同。

日志保留问题、代码、命令及模型响应，可能包含敏感信息。输出目录已忽略 Git 跟踪。
