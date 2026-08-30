# 两分钟演示与讲解脚本

## 演示目标

在两分钟内证明 Agent 不是预设答案脚本：它会先读取真实项目，发现 `add` 实现错误，修改代码，执行现有 `unittest`，并根据工具输出决定是否结束。测试文件明确禁止修改，避免模型通过改测试制造成功。

## 录制前准备

1. 使用 1920x1080 或更高分辨率，终端字体调到观众可读。
2. 提前安装项目并设置 API 环境变量；画面中不要打开、输入或回显密钥。
3. 运行 `.\scripts\prepare_demo.ps1`，确认 `tmp\demo-workspace` 中只有两个初始文件，再执行 `Set-Location .\tmp\demo-workspace`。
4. 单独运行一次选定模型，确认它支持 OpenAI 风格 tool calling；正式录制前再次重置演示目录。
5. 浏览器预先打开公开仓库首页，终端预先进入仓库根目录。

正式启动命令（默认把当前目录作为 workspace）：

```powershell
coding-agent --approval-mode auto --max-steps 12
```

出现 `task>` 后输入：

```text
先查看工作区并阅读 calculator.py。只修改 calculator.py，修复 add 函数，使现有测试通过，并禁止修改测试文件。使用 python -m unittest -v test_calculator.py 运行测试，并且只能根据真实成功输出总结。
```

第一轮完成后，在同一个 `task>` 再输入：

```text
再运行一次完全相同的 python -m unittest -v test_calculator.py，并确认是否修改过测试文件。
```

展示第二轮结果后输入 `/exit`。两次输入共享终端开头显示的同一个 Session ID。

## 120 秒时间线

### 0-15 秒：题目与定位

画面：公开仓库首页，然后切换终端。

解说：

> 这是我从零实现的命令行编程智能体，没有使用 LangChain 或任何 Agent SDK。模型只负责决定下一步，本地的对话管理、工具执行、终止条件和错误处理都由仓库中的代码实现。

### 15-80 秒：真实任务

画面：运行上述启动命令并输入第一轮任务。等待模型时允许加速，但保留工具调用顺序。终端应依次显示 `list_files` 或 `read_file`、`replace_in_file` 或 `write_file`、`run_command` 和模型总结。随后输入第二轮验证要求，让画面保留同一个 Session ID 和新的测试输出。演示测试只使用 Python 标准库 `unittest`，不在录制时联网安装依赖。

解说：

> Agent 把任务、历史和六个工具的 JSON Schema 发给模型。模型返回 tool call 后，我会校验参数并在当前 workspace 本地执行。每个结果通过原始 tool-call ID 回填，所以模型能看到文件内容、修改是否成功和测试输出，再决定下一步。第二次输入仍使用同一个 Conversation 和 Session，因此模型能引用第一轮结果；但最大步数和重复调用计数会按用户输入重新计算。写入代码后，验证债务会跨轮保留，只有真实成功的测试、构建、lint 或类型检查才能清除。

如果首次 unittest 失败，不要剪掉恢复过程；这是证明循环真实运行的好素材。只压缩纯等待时间。

### 80-105 秒：展示结果

画面：显示 `calculator.py`、未变化的测试文件哈希和 unittest 通过信息，可用 `git diff --no-index examples\buggy-calculator tmp\demo-workspace` 辅助展示。

解说：

> 这里不是固定脚本：离线端到端测试用的是脚本化模型，但刚才演示调用的是真实模型，文件和命令工具始终在本机执行。第一轮模型没有工具调用、且不存在未清偿的验证债务时，只结束当前输入；我还能在同一个会话继续要求它复查。

### 105-120 秒：设计亮点与仓库

画面：README 架构图和 Git 提交历史。

解说：

> 我把安全边界和可解释性放在功能数量之前：路径不能逃出 workspace；命令分级审批；重复三次相同调用会熔断；上下文压缩不会拆散 assistant 与 tool 消息。完整测试、设计文档和提交历史都在这个公开仓库。

## 剪辑检查

- 成片不超过 2:00，MP4，不超过十进制 200 MB。
- 不显示 API key、Authorization 头、`.env`、密码管理器或个人通知。
- 保留任务文本、至少一次文件读取、一次修改、一次测试和最终总结。
- 倍速片段标注倍速，不用剪辑制造不存在的成功结果。
- 最后运行 `python scripts/check_submission.py --readme README.txt --video <视频路径>`。

仓库内的证据视频可用以下命令复现。先执行 `uv sync --extra dev --extra demo --no-editable`，并确保 Windows 已安装微软雅黑、Microsoft Huihui 中文语音，且 `ffmpeg`、`ffprobe` 在 PATH 中：

```powershell
uv run --no-sync python scripts/render_demo_video.py `
  --repository . `
  --session-id <32位真实会话ID> `
  --output submission/何东泽-编程智能体演示.mp4
```

渲染器会校验会话模型、任务、assistant/tool 配对、精确工具参数、受保护测试哈希和最终源码，并独立重跑 unittest；任一证据不一致都会拒绝生成视频。

## 面试速答

### 为什么不用模型一次性输出完整代码？

一次性生成看不到真实仓库状态，也不能根据测试失败调整。循环让模型通过工具逐步获取证据，但实际副作用仍由本地可控代码执行。

### 为什么用精确替换而不是让模型直接覆盖所有文件？

精确替换要求旧文本和预期匹配数都正确，能避免定位错误时静默改坏多个位置；新文件或完整重写仍可使用 `write_file`。

### 上下文为什么按字符而不是 token？

不同兼容模型的 tokenizer 不一致。字符预算不精确，但确定、无额外依赖；单条工具输出先截断，旧 assistant/tool 组再整体摘要，因此不会破坏协议配对。

### 安全策略能否保证绝对安全？

不能。它是应用层防护，不是 OS 沙箱。路径约束和命令规则能挡住明显风险，但 PowerShell 可间接产生副作用。默认 ask、版本控制以及独立容器或账户仍然必要。

### 如何判断循环应该结束？

正常结束是模型返回没有 tool calls 的最终文本；异常结束包括最大轮数、连续三次相同工具调用、模型接口失败和 Ctrl+C。异常路径使用非零退出码，不伪装成完成。

### 如何证明 API key 没泄漏？

配置只从环境读取；`.env` 和 session 目录被忽略；JSONL 对包含 key、authorization、token 的字段递归脱敏；最终还会扫描当前文件和完整 Git 历史。
