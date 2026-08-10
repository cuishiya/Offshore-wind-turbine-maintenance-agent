# 海上风电机组维检 Agent 设计规格

## 1. 项目目标

实现一个可运行的海上风电机组维检问答系统。用户通过 Streamlit Web UI 使用自然语言查询风机状态、告警记录、维检工单、故障处理办法和作业合规性。系统使用单个 LangChain ReAct Agent，根据问题选择数据库工具、RAG 工具或依次使用两者，并基于本轮取得的证据回答。

系统必须遵守以下边界：

- SQLite 数据库只读，不提供写入、更新、删除或建表能力。
- 数据库内容不进入向量索引，由受控结构化工具生成参数化 SQL 查询。
- 两份业务 Markdown 文档使用本地 RAG 检索，不把完整文档放入大模型上下文。
- 回答展示使用的数据表、数据库记录、文档、章节或条款。
- 资料未提供现场安全条件、责任调查结论等信息时，明确说明证据不足。
- 4 个示例问题和 7 个公开考察问题构成自动化验收集，验证关键事实、结论和引用，不要求逐字复现参考答案。

## 2. 已确认的技术选择

- 语言：Python 3.11.15。
- 运行环境：独立 Conda 环境 `offshore-wind-agent`；安装、测试、模型下载和运行均在该环境中完成。
- Web UI：Streamlit。
- Agent 框架：LangChain `create_agent`，单智能体 ReAct。
- 推理和回答模型：DeepSeek `deepseek-v4-flash`。
- 模型配置：使用 `conda env config vars set` 将 `DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL=deepseek-v4-flash` 和 `EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5` 保存到 `offshore-wind-agent` 环境；密钥不写入仓库。兼容当前 Windows 用户环境中的 `DeepSeek_API_KEY`，用于首次向 Conda 环境安全迁移。
- 数据库：Python 标准库 `sqlite3`，URI 只读连接和参数化 SQL。
- 文档 Embedding：`BAAI/bge-small-zh-v1.5`，普通 CPU 推理，首次从 Hugging Face 下载并使用本地模型缓存。
- 向量索引：NumPy 归一化向量矩阵和 JSON 元数据，不引入 Chroma、Milvus 等独立向量数据库。
- 数据验证：Pydantic。
- 测试：pytest；所有测试放在仓库根目录的独立 `tests/` 目录中。

## 3. 范围和非目标

### 3.1 本期范围

- 查询 `alarm_records` 和 `maintenance_records`。
- 查询最新告警、闭区间告警、工单详情和重复故障。
- 检索《故障处理手册》和《海上风电机组检修作业与安全管理规程》。
- 多步融合数据库事实、故障手册技术建议和安全规程管理要求。
- Streamlit 展示问题输入、执行状态、最终答案、数据库证据和 RAG 来源。
- 对已知资料不足进行保守表达。
- 提供可重复运行的单元、集成和真实模型评测。
- 提供 `environment.yml` 创建唯一支持的默认 Conda 环境，并要求所有项目命令先激活该环境。

### 3.2 非目标

- 不实现多智能体。
- 不实现数据库自然语言任意 SQL。
- 不把数据库行向量化。
- 不实现独立向量数据库或云端 Embedding 服务。
- 不实现长期会话记忆、用户体系、多租户和权限管理。
- 不实现复杂重试、自动修复、性能压测或并发测试。
- 不做浏览器自动化或 UI 冒烟测试；只要求 UI 功能展示。
- 不实现生产级监控和部署平台。

## 4. 总体架构

```text
┌──────────────── Streamlit UI ────────────────┐
│ 聊天输入 │ 示例问题 │ 检索状态 │ 最终回答     │
│ 数据库证据表格 │ RAG 文档来源 │ 简要执行过程  │
└──────────────────────┬───────────────────────┘
                       │
              Application Service
                       │
┌──────────────────────▼───────────────────────┐
│       LangChain create_agent 单智能体         │
│ DeepSeek V4 Flash │ System Prompt │ 工具集合  │
│ 最大步骤限制 │ 工具错误反馈 │ 结构化最终输出  │
└───────────┬─────────────────────┬────────────┘
            │                     │
   Database Tools             RAG Tool
            │                     │
  SQLite Repository       Local Retriever
            │                     │
   只读参数化 SQL      Markdown → BGE → 本地索引
```

LangChain 只承担模型接入、ReAct 工具循环和消息管理。数据库访问、SQL 生成、Markdown 切分、Embedding、索引、证据结构和引用检查均由项目代码实现。不使用 LangChain VectorStore、现成 Retrieval Chain 或自定义复杂 LangGraph 工作流。

## 5. 组件职责

### 5.1 Streamlit UI

UI 负责：

- 提供聊天输入和示例问题。
- 展示“查询告警记录”“检索安全规程”等公开进度事件。
- 展示最终回答。
- 使用表格展示本轮使用的数据库记录。
- 展示 RAG 命中的文档名、标题路径、条款和文本片段。
- 展示精简工具轨迹，不展示模型内部推理。

UI 不直接访问数据库、Embedding 模型或 DeepSeek API。

### 5.2 Application Service

`application.py` 提供面向 UI 的统一问答入口，例如 `ask(question) -> AgentAnswer`。它负责：

- 建立单次运行上下文。
- 调用 LangChain Agent。
- 收集工具产生的进度事件和证据。
- 将 Agent 结果整理为统一的 `AgentAnswer`。
- 捕获模型、数据库和 RAG 的基础异常并返回简短错误。

它不负责 SQL、文档检索或 UI 渲染。

### 5.3 Schemas

`schemas.py` 使用 Pydantic 定义模块边界，不包含业务逻辑。主要对象包括：

- 告警和工单工具输入。
- 重复故障分析输入和输出。
- `DatabaseEvidence`。
- `DocumentEvidence`。
- `AgentAnswer`。

### 5.4 LangChain Agent

Agent 使用 `deepseek-v4-flash` 和 LangChain `create_agent`。工具循环最多执行 6 步。System Prompt 只定义行为规则：

- 回答资料内事实前必须先调用工具取得证据。
- 数据事实使用数据库工具。
- 技术知识和管理条款使用 RAG 工具。
- 必要时连续使用两类工具。
- 工单判断必须同时关注优先级、状态、处理记录、观察时间和备件字段。
- `COMPLETED` 不能自动解释为关闭合规。
- 资料缺失时明确说明无法确认。
- 引用只能来自本轮工具结果。

具体故障知识和规程条款不复制到 System Prompt。

### 5.5 数据库工具

提供四个 LangChain 工具：

1. `query_alarm_records`：按风机、故障代码、时间闭区间、告警状态等过滤并排序告警。
2. `get_latest_alarm`：按 `occurred_at DESC, alarm_id DESC` 获取风机最新告警。
3. `query_maintenance_records`：按风机和故障代码等条件查询工单，始终返回工单判断所需全部字段。
4. `analyze_repeat_fault`：查询相关告警并用程序执行连续 24 小时滑动窗口分析。

工具不接受 SQL 字符串。底层 Repository 只实现预定义 `SELECT`，使用字段白名单和参数绑定。数据库通过 SQLite URI `mode=ro` 打开。

`get_latest_alarm` 的证据至少包含 `alarm_id`、`turbine_id`、`turbine_model`、`turbine_status`、`fault_code`、`fault_name` 和 `occurred_at`。最终答案必须说明状态来自哪条最新告警记录。

`query_maintenance_records` 的证据必须同时包含 `priority`、`status`、`resolution_note`、`observation_minutes`、`required_part` 和 `part_available`，不能只返回工单是否存在。

### 5.6 RAG

RAG 只索引：

- `故障处理手册.md`。
- `海上风电机组检修作业与安全管理规程.md`。

主要组件：

- `MarkdownLoader`：读取 UTF-8 Markdown。
- `HeadingChunker`：按标题层级和完整条款切分。
- `BgeEmbedder`：封装本地 `BAAI/bge-small-zh-v1.5`。
- `LocalVectorIndex`：保存和加载归一化 NumPy 向量矩阵。
- `KnowledgeRetriever`：计算余弦相似度并对完整故障代码、标题和条款号进行召回加权。
- `search_knowledge_base`：提供给 Agent 的 LangChain 工具。

故障手册按“故障代码 + 触发条件/原因分析/注意事项”等子标题切分；安全规程按完整编号条款切分。列表与所属标题保持在同一个 Chunk。每个 Chunk 保存：

- `chunk_id`。
- 文档名。
- 完整标题路径。
- 条款号或故障代码。
- Chunk 文本。

检索默认返回 Top 4，最大返回 Top 6。完整故障代码和条款号匹配属于 RAG 召回阶段的元数据加权，不构成另一套知识系统。

## 6. RAG 索引生命周期

本地索引保存在运行时缓存目录：

```text
data/rag_index/
├── manifest.json
├── chunks.json
└── vectors.npy
```

`manifest.json` 保存源文档哈希、Embedding 模型名称、向量维度和索引版本。启动时：

1. 检查索引是否存在。
2. 比较文档哈希和模型名称。
3. 有效时直接加载。
4. 缺失或发生变化时重新切分和向量化。

完整 Markdown 不会在生成答案时进入 DeepSeek 上下文，只有本轮 Top-K Chunk 会作为工具结果返回。

## 7. 单次问答数据流

### 7.1 主流程

```text
用户问题
→ application 创建 RunContext
→ LangChain Agent 选择工具
→ 工具执行并登记结构化证据
→ Agent 根据结果决定是否继续查询
→ DeepSeek 生成最终回答
→ application 检查引用来自本轮证据
→ Streamlit 展示回答与证据
```

`RunContext` 仅存在于当前问题，保存公开进度、数据库证据、RAG 证据和基础错误，不作为长期记忆。

### 7.2 数据库证据

数据库工具返回结果行及证据元数据。即使结果为空，也保留表名和查询条件，用于支持“数据库没有查到符合条件记录”的负向结论。空查询结果、字段为 `NULL` 和查询失败必须区分。

### 7.3 重复故障

次数和连续 24 小时滑动窗口由确定性 Python 代码计算，不由模型自行数数。工具返回查询范围总次数、最大窗口、窗口内记录和是否达到 3 次。重复故障的业务定义和处理要求仍由 Agent 通过 RAG 检索规程取得。

### 7.4 多源问题

以 T03/24002 为例：

1. `analyze_repeat_fault` 得到指定区间内 4 次。
2. `query_maintenance_records` 得到 `NORMAL / OPEN` 工单及全部工单字段。
3. RAG 检索重复故障定义、HIGH 工单和禁止反复复位条款。
4. RAG 检索心跳故障排查顺序和安全注意事项。
5. DeepSeek 融合证据回答。

Agent 可以调整工具顺序，但必须获得支撑结论的证据。

## 8. 输出和证据展示

`AgentAnswer` 至少包含：

- `answer`：面向用户的最终回答。
- `database_evidence`：本轮使用的数据库证据列表。
- `document_evidence`：本轮使用的 RAG Chunk 列表。
- `limitations`：资料不足说明。
- `steps`：可公开的精简工具步骤。

每项证据拥有唯一 ID。`application.py` 仅做基础检查：最终引用必须存在于本轮已收集证据。若不满足，显示基础错误提示，不实现复杂自动修复循环。

## 9. 精简错误处理与数据边界

### 9.1 最新状态

对“最近一次状态”类问题，答案必须说明状态来自具体最新告警记录，并包含记录编号和发生时间，不描述为实时状态。

### 9.2 工单判断

判断工单安排或关闭合规性时，必须同时关注优先级、状态、处理记录、观察时间和备件字段，不能只看是否存在工单，也不能仅凭 `COMPLETED` 判断合规。

### 9.3 证据不足

数据库和文档没有现场安全条件、隔离验电状态、母线电压、人员环境或责任调查结论时，回答“现有资料无法确认，需要现场核实”，不使用模型自身知识补造。

### 9.4 数据库只读

数据库使用 `mode=ro` 连接；Repository 只提供预定义 `SELECT`；工具不接受 SQL；项目不实现任何写入、更新、删除或建表接口。

### 9.5 基础异常

DeepSeek、数据库或 RAG 调用失败时，由 `application.py` 捕获并显示简短错误。RAG 零召回时说明没有找到足够文档依据，不把完整文档传给模型。不实现复杂重试、自动恢复或攻击测试。

## 10. Streamlit 展示

页面包含：

- 项目标题和能力边界。
- 示例问题入口。
- 聊天历史与输入框。
- 当前检索状态。
- 最终回答。
- 数据库证据表格。
- RAG 文档来源折叠区。
- 精简查询步骤和证据不足提示。

UI 目标是信息清楚和依据可检查，不追求复杂视觉效果。

## 11. 代码与测试目录

```text
.
├── environment.yml
├── pyproject.toml
├── README.md
├── Related_files/
├── data/
│   └── rag_index/                 # 运行时生成，不提交向量文件
├── src/
│   └── wind_agent/
│       ├── config.py
│       ├── schemas.py
│       ├── application.py
│       ├── agent/
│       │   ├── factory.py
│       │   ├── prompt.py
│       │   └── events.py
│       ├── database/
│       │   ├── connection.py
│       │   ├── repository.py
│       │   └── tools.py
│       ├── rag/
│       │   ├── loader.py
│       │   ├── chunker.py
│       │   ├── embedder.py
│       │   ├── index.py
│       │   └── tool.py
│       └── ui/
│           └── app.py
└── tests/                         # 与运行代码完全分离
    ├── unit/
    │   ├── test_database_tools.py
    │   ├── test_repeat_fault.py
    │   ├── test_chunker.py
    │   └── test_retriever.py
    ├── integration/
    │   └── test_agent_tools.py
    └── evals/
        ├── example_questions.json
        ├── public_questions.json
        └── test_live_eval.py
```

测试辅助代码和评测数据不得放入 `src/wind_agent/`，避免 Agent、数据库工具或 RAG 工具因测试逻辑而臃肿。

`environment.yml` 只记录环境名、Python 3.11.15 和 pip，不记录任何密钥。Conda 只负责 Python 与 pip；LangChain、Sentence Transformers、Streamlit 及其他 Python 包统一由该环境内的 pip 按 `pyproject.toml` 安装，避免重复依赖清单。创建环境后，通过 Conda 环境变量配置 API 密钥、DeepSeek 模型名和 Embedding 模型名；配置变量后重新激活环境使其生效。不得把包含密钥的 `conda env export` 输出提交到仓库。

## 12. 测试策略

### 12.1 默认离线测试

默认 `pytest` 不调用 DeepSeek，覆盖：

- 最新告警、闭区间、双键工单查询。
- T03/24002 为 4 次，T07/24012 为 2 次。
- T07/24012 工单空结果。
- T09 工单备注和 15 分钟观察时间。
- Markdown 标题切分。
- 24002、远程复位、重复故障、EEPROM 关闭和 24012 检查项召回。
- RAG 返回文档名、标题路径、条款号和 Chunk ID。
- 使用 LangChain 假模型或预设 Tool Call 验证数据库、RAG 和多工具流程。
- `application.py` 能收集证据并生成 `AgentAnswer`。

### 12.2 真实模型评测

`pytest -m live_eval` 使用真实 `deepseek-v4-flash` 执行 4 个示例问题和 7 个公开问题。每个案例定义：

- 必须出现的关键事实。
- 可接受的结论表达。
- 必须使用的数据表。
- 必须命中的文档或条款。
- 禁止出现的无依据结论。

评测比较关键数字、事实、结论语义和来源，不比较完整答案文本，并生成简单通过/失败报告。

### 12.3 明确不做

- UI 冒烟测试。
- 浏览器自动化。
- 性能和并发测试。
- 复杂安全测试。
- 逐字答案匹配。

## 13. 验收标准

项目满足以下条件时可进入完成验收：

1. Streamlit 页面可以完成提问并展示回答、数据库证据和 RAG 来源。
2. 项目在独立 `offshore-wind-agent` Conda 环境中安装、测试和运行，所需模型配置来自该环境。
3. Agent 使用 LangChain 单智能体 ReAct，并接入 `deepseek-v4-flash`。
4. 数据库查询仅通过受控结构化工具和参数化只读 SQL。
5. 文档使用 `bge-small-zh-v1.5` 和轻量本地向量索引完成 RAG。
6. 生成阶段不向模型发送完整数据库或完整文档。
7. 最新状态、工单判断、重复故障和证据不足符合题目边界。
8. 默认离线测试通过。
9. 11 个真实模型评测案例的关键事实、结论和引用通过验收；答案不要求逐字一致。
10. README 说明 Conda 环境创建、环境级模型配置、模型下载、启动、测试、设计取舍和已知限制。

## 14. 开发阶段

开发按依赖顺序推进，不设置严格时间切片：

1. 建立并激活独立 Conda 环境，再创建项目结构、环境级配置和公共数据模型。
2. 以测试驱动方式完成只读数据库 Repository 和结构化工具。
3. 以测试驱动方式完成 Markdown 切分、Embedding、索引和检索。
4. 接入 LangChain Agent、DeepSeek 和运行上下文。
5. 完成 Application Service 和证据输出。
6. 完成 Streamlit 展示。
7. 建立 11 题评测集并运行离线及真实模型验收。
8. 完成 README、限制说明和最终验证。
