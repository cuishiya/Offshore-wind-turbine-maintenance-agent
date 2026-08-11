# LangChain 智能体与证据链

本章说明当前项目如何把“会推理的模型”限制在可核验的取证流程中。它是题目规模的本地实现：只读 SQLite、两份 RAG 资料和单轮问答；并未宣称具备生产环境的权限隔离、审计留存或高并发能力。系统总体边界可先看[第 02 章](./02-系统架构与完整调用链.md)。

## 1. 为什么是单 Agent / ReAct

问题常同时含“发生了什么”和“规定如何要求”。前者须查记录，后者须查手册或规程；固定编排无法预先知道要查哪台机、哪种故障、是否还需补一条规则。因此项目使用一个 Agent 反复执行“理解问题 → 调工具取观察结果 → 再决定下一步 → 形成回答”的 ReAct 式循环，而不是拆成多个相互传递结论的 Agent。[`build_agent`](../../src/wind_agent/agent/factory.py) 将工具与系统提示词一起交给 LangChain，运行时的递归上限为 13，见[`AgentApplication.ask`](../../src/wind_agent/application.py)。

“单 Agent”不是让模型自由发挥。提示词要求把复合判断拆成独立证据主题；例如急停工单要分别取优先级和禁止远程复位条款，重复故障要分别取定义、优先级和处理要求。[提示词](../../src/wind_agent/agent/prompt.py) 还规定资料缺失时说“现有资料无法确认，需要现场核实”。提示词是行为约束，不是安全保证；真正的输入校验、只读查询和引用校验仍由代码完成。

## 2. DeepSeek + LangChain 的真实装配

模型由 [`build_model`](../../src/wind_agent/agent/factory.py) 构造为 `ChatDeepSeek`：模型名来自配置，`temperature=0`、`timeout=60`、`max_retries=0`，并关闭 thinking；密钥以 `SecretStr` 参数传入，文档和代码都不应写入真实密钥。随后 [`create_agent`](../../src/wind_agent/agent/factory.py) 接收模型、工具和 `SYSTEM_PROMPT`，用 `ToolStrategy(AgentDraft, handle_errors=False)` 请求结构化输出。

`AgentDraft` 的固定字段是 `answer`、`citations`、`limitations`、`steps`；不是让模型返回任意 JSON。[Schema](../../src/wind_agent/schemas.py) 也约束工具输入：机组 ID、故障码、时间范围、状态、`top_k` 等均在进入仓储或检索器前校验。结构化输出提高接口稳定性，但不自动证明答案真实，故后面还必须核验引用与证据。

## 3. 五个工具及何时选用

[`AgentApplication`](../../src/wind_agent/application.py) 每次 `ask` 都新建收集器，再装配四个数据库工具和一个 RAG 工具：

| 工具 | 类型 | 适合的问题 | 返回的事实 |
| --- | --- | --- | --- |
| `query_alarm_records` | **基础查询** | 按机组、故障码、时间等条件查询普通告警列表 | 多条告警行 |
| `get_latest_alarm` | **特殊查询** | 固定执行“倒序排列 + 只取一条”，避免大模型自己理解“最新” | 按仓储规则取得的单条最新记录 |
| `query_maintenance_records` | **基础查询** | 查询工单，并固定返回判断所需的六个字段 | 工单行；无结果也是证据 |
| `analyze_repeat_fault` | **特殊查询** | 查询告警后，再执行连续 24 小时滑动窗口计算 | 计数、最大窗口和记录 |
| `search_knowledge_base` | **知识库检索** | 手册故障建议、规程与安全条款 | 可引用文档块，或零命中负证据 |

前四项由[`数据库工具`](../../src/wind_agent/database/tools.py)暴露，最后一项见[`RAG 工具`](../../src/wind_agent/rag/tool.py)。选择原则很简单：记录中的数值、状态和排序走数据库；“应该怎样做”的文本规则走 RAG；两类都出现时连续调用两类工具。最新告警必须报告具体 `alarm_id`、`occurred_at`，并表述为“最新一条告警记录对应的状态”，不能误称实时状态。[提示词](../../src/wind_agent/agent/prompt.py)

工具不是通用 SQL 或网页浏览入口。工单查询至少要有机组或故障码这一业务过滤条件，告警、重复分析和最新告警也各有受限参数模型；工具函数只把校验后的请求交给仓储，并把实际返回的行和过滤条件一同存入证据。[工具实现](../../src/wind_agent/database/tools.py)、[Schema](../../src/wind_agent/schemas.py) 因而“调用过工具”不等于“已经回答”：模型还要检查返回是否覆盖问题的每个前提，空工单结果也应作为可说明范围的证据，而不是自行补成没有工单。

## 4. 模型决策与确定性代码的分工

模型负责语义工作：识别问题的证据主题、决定先后工具、阅读返回片段并把资料组织成自然语言。确定性代码负责不可交给概率模型的边界：Pydantic 校验参数；仓储执行允许列表中的只读查询；检索器执行文档过滤与排序；应用设置调用深度并验证最终答案。[输入模型](../../src/wind_agent/schemas.py)、[工具构造](../../src/wind_agent/database/tools.py)。

例如模型不应根据常识把 `COMPLETED` 解释为合规。它必须同时取工单的 `priority`、`status`、`resolution_note`、`observation_minutes`、`required_part`、`part_available`，并查相应技术与管理条款；字段为空也要写明未填写或无法确认。[提示词](../../src/wind_agent/agent/prompt.py) 这使模型是“选择和解释者”，而不是数据库、规则引擎或安全审批人。

## 5. 每轮 EvidenceCollector 与线程安全 ID

每个提问都创建新的 `EvidenceCollector`，所以 Evidence ID 只代表本轮工具返回，不能把上一轮的 `db-001` 拿来引用。数据库结果登记为 `DatabaseEvidence`，文档命中登记为 `DocumentEvidence`；二者含来源、过滤条件或标题路径、正文/行集等可回看信息。[收集器](../../src/wind_agent/agent/events.py)、[证据模型](../../src/wind_agent/schemas.py)

ID 由同一个递增计数器生成，如 `db-001`、`doc-002`。`add_database`、`add_document` 和零命中登记都持有同一把 `Lock`，因此即使一轮内并行工具调用，也不会产生重复 ID 或丢失登记。[实现](../../src/wind_agent/agent/events.py)；并发单测用屏障强制竞争计数器，仍检查 32 条记录完整且 ID 唯一。[测试](../../tests/unit/test_evidence_collector.py)

## 6. 三处引用校验与有序并集

回答有三份相互参照的数据：正文中渲染出的 `db-xxx`/`doc-xxx`、结构化 `citations` 列表、收集器实际持有的本轮 ID。应用先拒绝“没有任何证据”“结构化引用为空”以及任一结构化或正文 ID 不属于收集器的结果，统一返回“当前无法生成可验证回答”。[校验代码](../../src/wind_agent/application.py)、[拒绝未知引用测试](../../tests/integration/test_application.py)

通过校验后，最终引用不是盲信模型列表：先按正文首次出现顺序去重，再把结构化列表中未渲染但已知的 ID 追加到末尾；追加的 ID 同时补写为“证据引用”页脚。故最终是**有序并集**，既保留读者看到的引用顺序，也不静默丢掉有效结构化引用。[实现](../../src/wind_agent/application.py) 这能防止引用漂移，却不验证片段是否在逻辑上足以推出结论；直接证据要求仍主要来自提示词与人工评审。

这里有一个细节值得在面试中说清：实现校验的是“正文 ID 与结构化 ID 均为本轮已知 ID”，并不强制两份列表完全相同；随后由应用层归一化为最终版本。相关测试覆盖了正文漏写、正文多写未知 ID、结构化列表多写未知 ID、以及两者顺序不同的情况。[集成测试](../../tests/integration/test_application.py) 这种设计把展示层的小遗漏变成可补正的数据问题，同时把伪造或跨轮引用变成明确失败，而不是悄悄交付看似完整的答案。

## 7. 零工具、未知引用与一个多源例子

若模型没有调用工具却给出业务判断，收集器为空，应用会拒绝；集成测试用“当前已安全恢复运行”的无证据回答覆盖了该情形。[测试](../../tests/integration/test_application.py) 若 RAG 没有命中，工具仍登记 `matched=False`、`chunk_id="no-match"` 的 `doc-*`，表达“本次检索未找到匹配资料”，而非断言世界上不存在该规定。[工具](../../src/wind_agent/rag/tool.py)、[单测](../../tests/unit/test_rag_tool.py)

例：问“T06 的某安全链告警工单能否关闭，是否需要现场处置？”Agent 应查该机告警和工单，逐项报告六个工单字段；再分别检索规程第 2.1、4.1 条，必要时检索故障手册。它只能根据返回的 `db-*` 说明记录事实、根据 `doc-*` 说明条款；现场安全条件或责任结论未提供时，只能标出无法确认。不能以某个相近条款、工单已完成或模型常识替代缺失证据。

## 8. 面试高频追问

**为什么不用多 Agent？** 当前工具数少、证据都需在一份答案中合并；单 Agent 减少跨 Agent 传递的不可核验摘要。以后若拆分，也应传递原始证据 ID 而非只传自然语言结论。

**温度为零就可靠吗？** 只能降低采样随机性，不能消除误用工具、误解片段或外部数据变化；所以仍需要 schema、只读工具和本轮引用校验。[模型配置](../../src/wind_agent/agent/factory.py)

**引用校验的盲点？** 它验证 ID 的来源与顺序，不验证“这条证据是否充分支持结论”。复合问题依赖提示词要求分主题取证，仍应以场景测试和人工审阅检查充分性。

**为什么每轮重置收集器？** Evidence ID 是一次调用的临时索引；重置可避免会话历史中的旧证据被误当作当前数据，也使审阅者能把一个答案、一次工具调用和一组证据完整对应。代价是不能仅凭 ID 跨轮追溯，若需要长期审计，应另行设计持久化记录与访问控制，而非把内存收集器误作审计系统。
