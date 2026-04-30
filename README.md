# DeepSeek `reasoning_content` 问题复现 PoV

这个 repo 用于复现 DeepSeek-V4 模型在有些时候进行 tool_call 的时候, 返回的 reasoning_content 为空字符串, 但是现在有些 terminal coding agent 或者 AI IDE 收到 reasoning_content 为空的时候会会忽略掉这个字段, 导致 DeepSeek 服务端报错, Agentic Coding 过程中断.

于是我写了这个 POV.

## 报错

报错大概是这样的:

```
HTTP 400
{"error":{"message":"The `reasoning_content` in the thinking mode must be passed back to the API.","type":"invalid_request_error","param":null,"code":"invalid_request_error"}}
```

## 验证阶段

### DeepSeek-V4 API会不会真的有的时候 reasoning_content 空字符串?

答案是, 会的, 在我构建的的这个 POV 场景, 复现概率高达 59%.

```
╭─────────────────────────────────────────────────────────────────────── Repeat Summary ───────────────────────────────────────────────────────────────────────╮
│ Bad generations: 59/100 (59.00%)                                                                                                                             │
│ Tool-call rounds: 100/100                                                                                                                                    │
│ Reasoning present rounds: 41/100                                                                                                                             │
│ Elapsed: 161.14s                                                                                                                                             │
│ Logs: Z:\works\github.com\public\kimi-cli-benchmarker\DOCUMENTS\deepseek-reasoning-content-field-issue-pov\pov-repeat-logs\request-step-043-20260430T113452Z │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯

```

### 那么出现 reasoning_content 为空字符串的时候该怎么办?


经过验证, 答案是必须原样传回去. 即也在 context 中保留这个值为空字符串的字段. 不能是空对象, 也不能丢掉.

```
$ uv run python ./verify_reasoning_echo_variants.py
╭───────────────────────────────────────────────────────────────────── Reasoning Echo Variants ──────────────────────────────────────────────────────────────────────╮
│ POST https://api.deepseek.com/chat/completions                                                                                                                     │
│ request Z:\works\github.com\public\kimi-cli-benchmarker\DOCUMENTS\deepseek-reasoning-content-field-issue-pov\case-2026-04-30T11-00-01-step43\request-step-044.json │
│ patch messages[49].reasoning_content                                                                                                                               │
╰────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
                                                                             reasoning_content echo validation
┏━━━━━━━━━━━━━━┳━━━━━━┳━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ variant      ┃ HTTP ┃ accepted ┃ elapsed ┃ preview                                                                                                                                      ┃
┡━━━━━━━━━━━━━━╇━━━━━━╇━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ empty-string │ 200  │ yes      │ 13.02s  │ data: {"id":"adeae285-8395-429d-9337-e4a371b5ae6a","object":"chat.completion.chunk","created":1777549971,"model":"deepseek-v4-pro","system_f │
│ empty-object │ 400  │ no       │ 1.14s   │ {"error":{"message":"Failed to deserialize the JSON body into the target type: messages[49]: invalid type: map, expected a string at line 1  │
└──────────────┴──────┴──────────┴─────────┴──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
╭──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ Logs: Z:\works\github.com\public\kimi-cli-benchmarker\DOCUMENTS\deepseek-reasoning-content-field-issue-pov\reasoning-echo-logs\request-step-044-20260430T115249Z │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
```


### 那就原样传回去呗? 废什么话呀?

关键是, 现有的各种 terminal coding agent 或者 AI IDE 这并不是默认行为, 它们大部分的默认行为是直接把字段丢掉了, 导致 DeepSeek-V4 API 报错.

所以现在的解决方法是, 要么等官方修复, 要么你用的 IDE 或者 coding agent 是开源的, 自己 fork 一个版本魔改. 

另外, 如果你的 Agent 项目要使用 DeepSeek-V4 也要注意这个坑. 避免运行到一半直接报错退出. 

以及, 报错重试不太行的, 因为 DeepSeek-V4 在我 POV 这个场景, 59% 的概率都会为空. 如果重试次数为 3, 那偶尔都不够用. 所以还是老实的把问题解决为好.


## 本 POV 使用方法.


本目录用于复现并拆解一个 DeepSeek thinking mode + tool call 场景的问题：assistant
消息里出现了 `tool_calls`，但没有可回传给 API 的 `reasoning_content`。

官方参考：

- [Models & Pricing](https://api-docs.deepseek.com/quick_start/pricing)
- [Thinking Mode](https://api-docs.deepseek.com/guides/thinking_mode)

## 实验方式（固定使用 case 目录里的捕获请求）

`pov_chat_replay.py` **只**通过 OpenAI 兼容的整包请求 JSON 调 `POST .../chat/completions`，不再读取
`subject-context.jsonl`。默认使用本仓库内的
[`case-2026-04-30T11-00-01-step43/request-step-043.json`](case-2026-04-30T11-00-01-step43/request-step-043.json)：
在相同上下文下让模型再生成一轮 assistant，用于统计「带 `tool_calls` 但缺少可回传
`reasoning_content`」的坏生成比例（本 PoV 场景下曾观测到约 59%）。

将 `POV_REQUEST_JSON` 指向
[`request-step-044.json`](case-2026-04-30T11-00-01-step43/request-step-044.json) 时，请求体里已包含那条坏
assistant，更适合稳定复现 thinking mode 在后续回传上的 400（与 `verify_reasoning_echo_variants.py`
互补：后者专门测空字符串 vs 空对象回传）。

`POV_REPEAT` 默认为 `100`：大于 `1` 时进入重复实验模式，每轮写
`round-XXX-request.json`、`round-XXX-response.txt`、`round-XXX-diagnosis.json`，最后写
`summary.json`。日志目录默认 `./pov-repeat-logs/<request-stem>-<timestamp>/`，也可用
`POV_REPEAT_LOG_DIR` 指定。设为 `1` 时只发单次请求并在终端打印诊断摘要。

并行跑重复实验：设置 `POV_PARALLEL`（见下方示例）。建议先用较小并发（如 `4`）避免触发限流。

## 运行

1. 复制 [`.env.example`](.env.example) 为 `.env`，填写 `POV_API_KEY`、`POV_BASE_URL`、
   `POV_MODEL`（若使用捕获 JSON 内的 `model` 字段且与网关一致，可按需保留 `.env` 中的模型名；
   请求体仍以 JSON 文件为准）。
2. 从仓库根目录运行（按你的目录结构调整路径）：

```bash
uv run python DOCUMENTS/deepseek-reasoning-content-field-issue-pov/pov_chat_replay.py
```

也可以进入本目录后运行：

```bash
uv run python pov_chat_replay.py
```

默认即使用 `case-2026-04-30T11-00-01-step43/request-step-043.json`。若要显式指定或切换为
`request-step-044.json`：

```bash
POV_REQUEST_JSON=./case-2026-04-30T11-00-01-step43/request-step-044.json \
POV_REPEAT=1 \
  uv run python pov_chat_replay.py
```

并行 100 次（仍以默认 `request-step-043.json` 为例）：

```bash
POV_REQUEST_JSON=./case-2026-04-30T11-00-01-step43/request-step-043.json \
POV_REPEAT=100 \
POV_PARALLEL=4 \
  uv run python pov_chat_replay.py
```

若要验证「回传空字符串 / 空对象的 `reasoning_content` 是否会被 API 接受」，运行：

```bash
uv run python verify_reasoning_echo_variants.py
```

该脚本默认读取 `case-2026-04-30T11-00-01-step43/request-step-044.json`，自动定位那条
有 `tool_calls` 但缺 `reasoning_content` 的 assistant，分别派生：

- `empty-string`：`reasoning_content: ""`
- `empty-object`：`reasoning_content: {}`

然后各 POST 一次，并把请求、响应和汇总写入
`./reasoning-echo-logs/<request-stem>-<timestamp>/`。可用 `POV_ECHO_REQUEST_JSON`、
`POV_ECHO_MESSAGE_INDEX`、`POV_ECHO_LOG_DIR` 覆盖默认值。

## 聚合 benchmark 原始日志

重新跑 benchmark 后，如果 `.kimi-benchmark/` 中存在 `subject-raw-requests.jsonl` 和
`subject-raw-responses.jsonl`，可以用本目录的脚本按 `benchmark_subject_http_step` 聚合原始
请求与流式返回：

```bash
uv run python DOCUMENTS/deepseek-reasoning-content-field-issue-pov/aggregate_raw_logs.py \
  benchmarks/benchmark-bench-deepseek-v4-pro-max-YYYY-MM-DDTHH-MM-SS+00-00 \
  --write-aggregated
```

输出会写到对应 `.kimi-benchmark/aggregated-raw-steps.jsonl`，每行是一轮 subject API 调用的
完整请求和重组后的返回，便于挑出缺失 `reasoning_content` 的 step 做最终 PoV。

## 常用环境变量

- `POV_REQUEST_JSON`：请求 JSON 路径；不设时脚本默认使用
  `./case-2026-04-30T11-00-01-step43/request-step-043.json`。
- `POV_REPEAT=100`：重复请求次数；`1` 为单次 POST。
- `POV_PARALLEL=4`：重复实验的并行子进程数；`1` 表示串行执行。
- `POV_REPEAT_LOG_DIR=./pov-repeat-logs/manual-run`：重复实验日志输出目录。
- `POV_ECHO_REQUEST_JSON=./case-.../request-step-044.json`：`verify_reasoning_echo_variants.py`
  使用的请求 JSON。
- `POV_ECHO_MESSAGE_INDEX=49`：手动指定要 patch 的 assistant 消息下标。
- `POV_ECHO_LOG_DIR=./reasoning-echo-logs/manual-run`：空字符串/空对象回传验证的日志目录。
