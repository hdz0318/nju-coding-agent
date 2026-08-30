仓库地址：https://github.com/hdz0318/nju-coding-agent

如何运行：需 Python 3.11+。执行“pip install .”，通过启动目录的 .env 或环境变量 CODING_AGENT_API_KEY、CODING_AGENT_BASE_URL、CODING_AGENT_MODEL 配置兼容模型。直接运行“coding-agent”会以当前目录为 workspace 进入连续对话；“coding-agent --workspace 项目目录”可指定其他目录；“coding-agent run "编程任务"”保留为一次性脚本模式。连续输入共享同一 Session、完整模型/工具历史和验证状态，输入 /exit 退出。进程环境优先于 .env，且 .env 只加载这三个白名单字段。

特色功能：未使用任何 Agent 框架或服务端文件、代码工具；自行实现模型通信、tool calling 解析、Agent 循环、上下文原子组压缩、最大轮次与重复调用熔断。提供受工作区约束的文件读写、搜索、精确替换和限时命令工具；命令分级审批，执行轨迹以脱敏 JSONL 保存并可恢复。代码写入后须取得成功的测试、构建、lint 或类型检查证据才能完成。离线测试可真实完成读代码、修复和运行 pytest 的完整流程。

其它说明：API key 从进程环境或启动目录的 .env 读取，仓库忽略本地配置、虚拟环境和会话日志。安全策略属于应用层防护，不等同于操作系统沙箱。完整架构、测试方法、限制及两分钟演示脚本见仓库 README.md 与 docs。
