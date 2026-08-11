# 应用服务与 Streamlit 界面

这一层负责把 Agent 变成一个可以输入问题、查看回答和检查证据的聊天页面。

```text
Streamlit 页面：接收问题和展示结果
        ↓
AgentApplication：执行一次完整问答
        ↓
数据库工具和 RAG 工具：取得证据
```

UI 不查询数据库，也不执行 RAG。它只调用应用层，然后把应用层返回的结果展示出来。

## 1. 应用是怎样创建的

程序启动时，[`build_application()`](../../src/wind_agent/bootstrap.py) 会准备四个主要对象：

1. 项目配置；
2. 只读数据库 Repository；
3. 本地 RAG 检索器；
4. DeepSeek 模型。

最后把这些对象组装成 `AgentApplication`。Streamlit 使用 `st.cache_resource` 缓存这个应用对象，避免页面每次刷新都重新加载 Embedding 模型和 RAG 索引。

真正处理用户问题的入口是 [`AgentApplication.ask()`](../../src/wind_agent/application.py)。它负责运行 Agent、收集证据、检查引用，最后返回统一的 `AgentAnswer`。

## 2. 页面展示哪些内容

页面主要有五部分：

| 页面区域 | 展示内容 |
| --- | --- |
| 示例问题 | 可以直接选择预设问题 |
| 聊天输入框 | 输入自己的问题 |
| 检索状态 | 显示正在查询数据库、检索知识库等过程 |
| 最终回答 | 显示 Agent 根据证据生成的结论和限制说明 |
| 证据区域 | 展示数据库记录和 RAG 文档来源 |

页面使用 `st.session_state.messages` 保存当前页面中的聊天记录。它只是当前 Streamlit 会话的页面状态，不是永久保存的聊天数据库。[页面实现](../../src/wind_agent/ui/app.py)

## 3. 用户提问后发生什么

一次提问的界面流程如下：

```text
用户输入问题
    ↓
UI 调用 run_question()
    ↓
run_question() 调用 AgentApplication.ask()
    ↓
Agent 循环调用数据库或 RAG 工具
    ↓
应用层返回 AgentAnswer
    ↓
UI 展示回答、状态和证据
```

`AgentAnswer` 是应用层交给 UI 的统一结果，主要包含：

| 字段 | UI 怎样使用 |
| --- | --- |
| `answer` | 显示最终回答 |
| `citations` | 显示回答引用的 `db-*`、`doc-*` 编号 |
| `limitations` | 提醒哪些信息仍然无法确认 |
| `database_evidence` | 展示数据库查询条件和返回记录 |
| `document_evidence` | 展示 RAG 命中的文档标题和内容 |
| `error` | 查询失败或引用不合法时显示错误 |

这样 UI 不需要理解 Agent 内部调用了哪些函数，只需要按照 `AgentAnswer` 的固定字段进行展示。

## 4. 为什么使用 `run_question()` 缓冲事件

Agent 执行过程中会产生一些状态消息，例如：

```text
正在查询最新告警记录
正在查询维检工单
正在检索故障手册与安全规程
```

这些消息可能由工具执行线程产生，而 Streamlit 页面组件应该由主线程更新。因此 [`run_question()`](../../src/wind_agent/ui/query.py) 使用一个简单队列暂存事件：

```text
工具产生 RunEvent
        ↓
放入事件队列
        ↓
AgentApplication.ask() 执行完成
        ↓
主线程取出事件并显示在状态区域
```

它的作用只是避免工具线程直接调用 Streamlit。当前实现会等整个问题处理完成后再统一读取事件，所以它不是实时流式输出。

## 5. 回答和证据怎样展示

应用成功返回后，页面会先显示最终回答，再提供两类证据：

- **数据库证据**：显示证据编号、查询的数据表、查询动作、过滤条件和返回记录。
- **RAG 文档来源**：显示证据编号、文档名称、标题路径和命中文本。

如果数据库没有查到匹配工单，页面仍会显示这次查询及空结果；如果 RAG 没有命中，页面会显示“未找到匹配片段”。这表示系统确实执行过查询，但不能据此编造缺失的信息。

如果应用层发现回答没有证据、引用了不存在的编号，或者运行过程中发生错误，UI 会显示错误信息，而不是把未经验证的回答当成正常结果。

页面的职责可以简单概括为：**接收问题，调用 `AgentApplication`，展示状态、回答和证据。所有查询与判断仍由应用层、Agent 和工具完成。**
