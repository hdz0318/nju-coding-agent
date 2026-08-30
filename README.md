# Coding Agent

一个不依赖 Agent 框架、核心循环完全自行实现的命令行编程智能体。它把任务和本地工具定义发送给 OpenAI 兼容模型，根据模型返回的 tool calls 读取或修改工作区、执行命令，再把结果送回模型，直到任务完成或安全终止。

公开仓库：<https://github.com/hdz0318/nju-coding-agent>

## 特色

- 自研 Agent 循环：模型请求、tool-call 解析、工具调度和停止条件均在本地实现。
- 六个本地工具：目录浏览、文件读取、文本搜索、文件写入、精确替换、命令执行。
- 上下文压缩：把 assistant/tool 消息视为原子组，压缩后不会留下孤立的工具结果。
- 证据门槛：代码写入或验证命令失败会产生验证债务，只有成功的测试、构建、lint 或类型检查命令才能清除。
- 安全策略：敏感路径和联接越界会被拒绝；命令采用 safe 明确许可、confirm 和 blocked 三档。
- 可恢复轨迹：执行事件写入忽略入库且脱敏的 JSONL，仅允许恢复未终止、协议完整的会话。
- 连续对话：直接运行 `coding-agent` 即以当前目录为工作区；后续输入共享同一 Session、完整模型/工具历史和验证状态。
- 可测试：默认测试完全离线，脚本化模型会真实完成一次“读代码、改代码、跑测试”的任务。
- Windows 友好：显式使用 UTF-8，已验证中文工作区路径。

## 快速开始

要求 Python 3.11 或更高版本。下面以 Windows PowerShell 和 [uv](https://docs.astral.sh/uv/) 为例：

```powershell
git clone https://github.com/hdz0318/nju-coding-agent.git
Set-Location nju-coding-agent
uv venv --python 3.11
uv pip install .
```

配置兼容服务。需要重复使用时，可在运行 `coding-agent` 的目录复制
`.env.example` 为 `.env`，再填写真实值：

```dotenv
CODING_AGENT_API_KEY=<你的 API key>
CODING_AGENT_BASE_URL=https://api.openai.com/v1
CODING_AGENT_MODEL=gpt-4.1-mini
```

程序只会从 `.env` 读取上述三个白名单字段，不会导入其他项目变量；当前
PowerShell 已设置的同名环境变量优先。也可以只为当前终端配置：

```powershell
$env:CODING_AGENT_API_KEY = Read-Host 'API key'
$env:CODING_AGENT_BASE_URL = 'https://api.openai.com/v1'
$env:CODING_AGENT_MODEL = 'gpt-4.1-mini'
```

默认在当前目录进入连续对话：

```powershell
.\.venv\Scripts\coding-agent.exe
```

看到 `task>` 后直接输入任务；模型给出本轮结果后仍可继续追问。例如先输入
`阅读当前项目，修复失败测试，并说明修改与验证结果`，下一轮再输入
`重新运行测试，并确认没有修改测试文件`。两轮共享同一个 Session ID、对话历史、
工具结果和验证状态。输入 `/exit` 正常退出；Windows 下也可按 Ctrl+Z 后 Enter
发送 EOF。

安装后支持以下形式：

```powershell
# 当前目录进入连续对话（默认）
coding-agent

# 指定其他项目进入连续对话
coding-agent --workspace "C:\path\to\project"

# 显式连续对话别名
coding-agent chat [options]

# 一次性模式，适合脚本和 CI
coding-agent run "<task>" [options]

coding-agent sessions --workspace <path>
coding-agent resume <session-id> [options]
```

查看所有参数：

```powershell
coding-agent --help
coding-agent run --help
```

## 配置

| 环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `CODING_AGENT_API_KEY` | 无，必填 | OpenAI 兼容服务的 API key |
| `CODING_AGENT_BASE_URL` | `https://api.openai.com/v1` | API 基础地址 |
| `CODING_AGENT_MODEL` | `gpt-4.1-mini` | 模型名称；可由兼容服务自定义 |

CLI 会自动读取启动目录下的 `.env`。`.env` 不存在时只读取进程环境；两者
同时存在时，进程环境优先。

常用命令行参数：

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--workspace` | 当前目录 | Agent 唯一允许操作的工作区 |
| `--max-steps` | `30` | 每条用户输入允许的最大模型轮数 |
| `--context-budget` | `120000` | 近似字符预算 |
| `--command-timeout` | `120` | 单条命令最长秒数 |
| `--approval-mode` | `ask` | `ask` 询问风险操作；`auto` 自动批准 confirm 操作 |

`auto` 只跳过 confirm 类操作的询问，blocked 命令始终拒绝。未知静态命令默认属于 confirm；动态调用、重定向、管道、命令拼接、环境变量路径和显式越界路径直接 blocked。

## 工作原理

```mermaid
flowchart LR
    U[用户任务] --> C[Conversation]
    C --> P[OpenAI-compatible HTTP]
    P --> R{响应类型}
    R -->|tool calls| T[本地 ToolRegistry]
    T --> S[路径与命令安全策略]
    S --> X[执行工具]
    X --> C
    R -->|final text| F[完成]
    C -->|超预算| K[原子组压缩]
    K --> P
```

Agent 每轮执行以下步骤：

1. 将 system prompt、用户任务、对话历史和工具 JSON Schema 发给模型。
2. 严格解析普通文本或一个/多个函数工具调用。
3. 在本机执行工具，把统一的 `{ok, output, error, metadata}` 结果写回对应 `tool_call_id`。
4. 对历史做预算检查和确定性压缩。
5. 模型返回无工具调用的文本且不存在未清偿的验证债务时完成；否则插入纠错提示并继续下一轮。

## 工具

| 工具 | 说明 |
| --- | --- |
| `list_files` | 按深度列出工作区目录，忽略 Git、虚拟环境和会话目录 |
| `read_file` | 按行读取 UTF-8 文本并附带行号 |
| `search_text` | 优先使用 ripgrep，缺失时回退到 Python 搜索 |
| `write_file` | 创建文件；覆盖现有文件时按策略确认 |
| `replace_in_file` | 仅在匹配数等于预期值时进行精确替换 |
| `run_command` | 在工作区内执行限时 PowerShell 命令并截断超长输出 |

## 终止条件

- 一次性 `run` 中，模型返回 final text 时正常完成，退出码 `0`；达到最大轮数或重复调用熔断为 `3`，模型接口错误为 `4`，Ctrl+C 为 `130`。
- 连续 chat 中，final text 只结束当前输入并回到 `task>`；每条输入独立计算 `--max-steps` 和重复调用次数。
- 连续 chat 的 Provider 错误、最大轮数、重复调用或执行中断只结束当前输入，不会丢弃先前历史或尚未清偿的验证债务。
- 输入 `/exit` 或 EOF 正常关闭整个 chat；等待输入时按 Ctrl+C 以 `130` 关闭。

HTTP 429、5xx、连接错误和超时采用有限指数退避；鉴权等永久性 4xx 错误不会重试。异常文本不会包含 Authorization 头。

## 上下文管理

工具输出进入历史前会受长度限制。超过预算时，系统保留 system prompt、原始任务和最新交互，把较旧的完整 assistant/tool 组替换为包含工具名、成功状态和相关路径的摘要。实现使用字符数而非供应商特定 tokenizer，因此逻辑可预测、与模型解耦，但字符预算不是精确 token 数。

## 安全边界

- 模型只能给出相对路径；解析后的目标必须仍位于 workspace 内，且不能读取 `.env`、`.git`、本地会话或虚拟环境。
- 符号链接或目录联接指向工作区外时会被拒绝。
- 递归删除、磁盘格式化、提权、编码/动态命令执行、重定向、命令拼接和 Git 历史重写属于 blocked。
- 删除、联网下载、安装依赖及 Git 写操作属于 confirm。
- 命令工具拒绝 `Get-Content`、`Select-String`、`rg` 等直接内容读取命令；模型必须使用受路径约束的文件读取和搜索工具。
- 命令有超时和输出上限，执行目录固定为 workspace。
- 子进程会剥离名称中包含 key、token、secret、password、auth 或 credential 的环境变量。
- API key 从进程环境或启动目录的 `.env` 读取；只加载三个 `CODING_AGENT_*` 白名单字段且不做变量插值。`.env`、`.coding-agent/` 和虚拟环境均忽略入库，文件读取和搜索工具拒绝访问 `.env`；轨迹还会按字段、凭据格式和当前配置值脱敏。

这是应用层风险降低措施，不是操作系统沙箱。命令工具会阻止常见的直接内容读取命令，但获准执行的项目脚本或测试仍具有当前用户对 workspace 的文件权限。如果 `.env` 位于 workspace 内，脚本仍可能读取它；需要隔离密钥时，应从 workspace 外的配置目录启动 Agent，并通过 `--workspace` 指向目标项目。PowerShell 是完整编程语言，自动执行不可信模型输出仍有风险；处理重要项目时应使用版本控制、隔离账户或容器，并保持默认 `ask` 模式。

## 开发与测试

当前仓库位于中文路径时，Python 3.11 的 editable `.pth` 可能被系统 GBK 错误解码。开发环境因此使用普通 wheel 安装，并由 pytest 的 `pythonpath=src` 读取最新源码：

```powershell
.\scripts\verify.ps1
```

该脚本执行完整 pytest、Ruff 格式与 lint、Pyright 和提交文本检查；随后构建明确的 wheel，安装到全新临时虚拟环境，并从源码目录外验证隔离导入路径及 `coding-agent --help`。默认测试不访问模型 API；`tests/test_e2e_offline.py` 使用脚本化 provider，但文件和命令工具都是真实执行的。视频提交检查另需系统 PATH 中存在 `ffprobe` 和 `ffmpeg`，它会验证 MP4 容器、可解码视频帧、时长不超过 120 秒且大小不超过十进制 200 MB。

## 目录结构

```text
src/coding_agent/
  agent.py       Agent 主循环与终止策略
  provider.py    OpenAI 兼容 HTTP 与响应解析
  context.py     消息原子组与压缩
  security.py    路径约束
  session.py     JSONL 轨迹与恢复
  cli.py         命令行装配与展示
  tools/         文件、搜索和命令工具
tests/           单元、集成和离线端到端测试
examples/        演示用项目
docs/            设计、实施计划和视频脚本
scripts/         验收、提交校验与演示准备脚本
```

## 演示

运行以下命令会重新生成一个未修复的临时计算器项目：

```powershell
.\scripts\prepare_demo.ps1
```

然后按照 [两分钟演示脚本](docs/demo-script.md) 运行 Agent。临时项目位于 `tmp/demo-workspace`，不会进入 Git。

视频渲染属于可选的 Windows 演示工具，不是 Agent 运行时依赖。执行 `uv sync --extra dev --extra demo --no-editable` 安装 Pillow，并确保系统具备微软雅黑、Microsoft Huihui 中文语音以及 PATH 中的 `ffmpeg`/`ffprobe`；完整渲染命令和证据校验条件见演示脚本。

## 已知限制

- 目前只实现非流式 Chat Completions 风格协议；不同“OpenAI 兼容”网关仍可能有字段差异。
- 命令策略采用保守的明确许可与语法拒绝，仍不可能静态理解所有 PowerShell 间接副作用。
- 上下文压缩是确定性的，不调用模型生成语义摘要。
- 会话恢复只接受未终止且 assistant/tool 调用组完整的历史。chat 会话恢复后先等待新输入，并从消息记录重建验证状态；不会猜测或修复缺失工具结果。

## 许可证

[MIT](LICENSE)
