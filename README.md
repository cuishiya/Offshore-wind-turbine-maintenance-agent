# 海上风电机组维检 Agent

这是一个基于证据回答风机告警、维检工单、故障处理和作业合规问题的单智能体应用。系统只把本轮工具取得的 SQLite 记录和 Markdown 检索片段作为业务依据，并在回答旁保留数据库表、记录、文档和章节来源。数据库连接为只读，工具只提供预定义参数化查询，不接受任意 SQL。

“最新状态”仅表示所提供数据库中按时间排序的最新告警记录，不代表风机实时状态。资料无法证明现场隔离、验电、人员环境或其他安全条件时，系统会说明证据不足并要求现场核实。

## 架构

```text
Streamlit UI
    │
    ▼
Application Service ── 收集本轮步骤与可核验证据
    │
    ▼
LangChain Agent / DeepSeek deepseek-v4-flash
    ├── SQLite 工具 ── 只读、参数化查询
    └── RAG 工具 ───── Markdown → BGE → 本地向量索引
```

## 环境创建与安装

唯一支持的默认运行环境是 `offshore-wind-agent`，使用 Python 3.11.15。Conda 只管理 Python 和 pip；LangChain、Sentence Transformers、Streamlit 等 Python 包由环境内的 pip 安装。

```powershell
conda env create -f environment.yml
conda activate offshore-wind-agent
python --version
```

环境创建后，将当前 Windows 用户级 legacy 变量 `DeepSeek_API_KEY`（混合大小写）安全迁移为项目使用的 canonical Conda 变量 `DEEPSEEK_API_KEY`（全大写）。Windows 环境变量查找通常不区分大小写，因此两种拼写在本机可能解析为同一变量；仍应在文档和跨平台配置中明确区分，项目统一使用 canonical 拼写。以下命令不输出密钥值，也不要把变量值、终端历史或环境导出文件提交到仓库：

```powershell
$deepseekKey = [Environment]::GetEnvironmentVariable("DeepSeek_API_KEY", "User")
if (-not $deepseekKey) { throw "User-level DeepSeek_API_KEY is not configured" }
conda env config vars set -n offshore-wind-agent "DEEPSEEK_API_KEY=$deepseekKey" DEEPSEEK_MODEL=deepseek-v4-flash EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
Remove-Variable deepseekKey
conda deactivate
conda activate offshore-wind-agent
```

如果用户级变量已经采用 canonical 名称 `DEEPSEEK_API_KEY`，请按该实际名称读取；不要在命令或文件中写入真实值。`conda env export` 可能包含通过 `conda env config vars set` 保存的变量；任何包含密钥的导出结果都不得提交。

激活环境后安装项目。此后每个项目命令都应先执行 `conda activate offshore-wind-agent`：

```powershell
python -m pip install -e ".[dev]"
```

## 模型与索引缓存

首次构建应用或运行 live evaluation 时，Sentence Transformers 会从 Hugging Face 下载 `BAAI/bge-small-zh-v1.5`；后续运行复用用户级 Hugging Face 模型缓存。应用生成的文档 chunks、向量和 manifest 保存在 `data/rag_index/`，当来源文档或模型发生变化时自动重建。模型缓存和 `data/rag_index/` 都是运行时产物，不应加入版本控制。

## 运行

先激活环境，再启动 Web 应用：

```powershell
conda activate offshore-wind-agent
streamlit run src/wind_agent/ui/app.py
```

页面提供问题输入、示例问题、公开执行步骤、最终回答、数据库证据表和 RAG 文档来源。

## Docker 部署

### 配置

Docker 部署需要 Docker Engine、Docker Compose v2，以及可访问 Hugging Face 和 DeepSeek API 的网络。复制环境变量模板，只在未纳入版本控制的 `.env` 中填写真实密钥：

Windows PowerShell：

```powershell
Copy-Item .env.example .env
notepad .env
```

Ubuntu 24.04：

```bash
cp .env.example .env
chmod 600 .env
nano .env
```

`.env` 中的 `DEEPSEEK_API_KEY` 必须替换为真实值。`APP_PORT` 默认为 `8501`，端口被占用时可改为其他宿主机端口。

### 构建与启动

```bash
docker compose config
docker compose up -d --build
docker compose ps
docker compose logs -f app
```

首次提问会下载 `BAAI/bge-small-zh-v1.5` 并创建 RAG 索引，耗时取决于服务器网络；Web 健康检查不会触发这一步。模型缓存和索引分别保存在 Docker named volume 中，容器重建后仍会保留。

当 `docker compose ps` 显示服务为 `healthy` 后，使用 Compose 返回的实际宿主机端口访问服务并在服务器本机检查健康端点：

```bash
APP_ENDPOINT="$(docker compose port app 8501)" || exit 1
APP_PORT="${APP_ENDPOINT##*:}"
case "$APP_PORT" in
  ''|*[!0-9]*) echo "无法从 Compose 端口映射获取 APP_PORT: $APP_ENDPOINT" >&2; exit 1 ;;
esac
printf '访问地址：http://服务器IP:%s\n' "$APP_PORT"
curl -fsS "http://127.0.0.1:${APP_PORT}/_stcore/health"
```

### Ubuntu 服务器部署与升级

首次部署：

```bash
read -r -p "GitHub HTTPS URL: " REPOSITORY_URL
git clone "$REPOSITORY_URL"
cd "$(basename "$REPOSITORY_URL" .git)"
cp .env.example .env
chmod 600 .env
nano .env
docker compose up -d --build
```

后续升级：

```bash
git pull --ff-only
docker compose up -d --build
docker compose ps
```

停止服务但保留模型缓存和 RAG 索引：

```bash
docker compose down
```

只有在明确需要重新下载模型并重建索引时，才删除持久卷；以下命令会删除这两个可恢复但需重新生成的缓存：

```bash
docker compose down --volumes
```

## 测试与真实模型验收

默认离线测试不会访问 DeepSeek，也不会执行标记为 `live_eval` 的付费案例：

```powershell
conda activate offshore-wind-agent
pytest
```

显式 live evaluation 会构建真实应用、使用本地 BGE embedding，并调用 DeepSeek API。API、模型下载或应用构建不可用时测试会失败并暴露根因，不会跳过：

```powershell
conda activate offshore-wind-agent
pytest -m live_eval tests/evals/test_live_eval.py -v
```

11 个自动化案例验证关键事实、业务结论以及所用表、文档和章节，不逐字比较完整答案：

- 4 个示例问题：T01 最新告警状态、24006 低穿处理、T05 急停工单合规、T08 控制单板更换条件。
- 7 个公开问题：T06 最新告警、T04 闭区间告警、24002 手册排查、禁止远程复位条件、T03 重复故障与工单升级、T09 已完成工单关闭条件、T07 非重复故障与空工单。

## 已实现能力

- 按风机、故障代码、告警状态和闭区间时间查询告警，并读取确定性的最新告警。
- 查询工单全部判断字段：优先级、状态、处理记录、观察时间、所需备件和备件可用性。
- 用确定性滑动窗口统计 24 小时重复故障。
- 检索《故障处理手册》和《海上风电机组检修作业与安全管理规程》，保留文档、完整标题路径和 chunk 证据。
- 融合数据库、技术手册与安全规程回答多源问题，并拒绝无证据的业务结论。

## 已知限制

- 只分析所提供数据库覆盖的日期范围，不提供实时风机状态或实时监控。
- 资料不包含完整现场安全状态和责任调查数据，系统不能替代现场核实或责任认定。
- 不提供任意 SQL、数据库写入、长期会话记忆或生产级权限体系。
- 未针对生产并发、性能压测、自动恢复和部署运维进行设计。

## AI 辅助开发说明

Codex 与 Superpowers 辅助了需求分析、架构设计、实施规划、测试和代码审查。所有业务事实与结论仍须由本项目提供的 SQLite 数据、故障手册和安全管理规程支撑；AI 辅助过程本身不是业务证据来源。
