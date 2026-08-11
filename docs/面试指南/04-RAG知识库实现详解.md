# RAG 知识库实现详解

本章只解释当前本地知识库：它索引《故障处理手册》和《海上风电机组检修作业与安全管理规程》，为 Agent 返回可引用的文档片段；不会把数据库行向量化，也不会自行作出业务结论。整体分层和一次问答中的证据边界见[第 02 章](./02-系统架构与完整调用链.md)。两份资料均为随题模拟资料，适用边界分别写在[手册](../../Related_files/故障处理手册.md)和[规程](../../Related_files/海上风电机组检修作业与安全管理规程.md)的开头。

## 1. 为什么数据库不用 RAG、文档使用 RAG

告警、工单属于列、过滤条件和排序都明确的结构化事实，应走只读、参数化查询；故障原因、处置步骤和安全条款是长文本，才按章节检索。这样不会把“某条记录是否存在”变成语义猜测，也能把命中的文档路径作为证据返回。该项目把两类能力分开：数据库由 `SQLiteRepository` 承担，知识库由 `KnowledgeRetriever` 承担，装配关系见[启动代码](../../src/wind_agent/bootstrap.py)；具体架构边界见[第 02 章第 2 节](./02-系统架构与完整调用链.md#2-每层的职责和边界)。

例如“24002 的安全注意事项”适合在手册中找对应小节；“某机组最近一条告警”则应由数据库按确定性排序取得。前者允许语义相近，后者必须精确，故不应共用一种查询机制。

这种分治也决定了回答的证据形态：RAG 命中携带文档名、标题路径、故障码、片段文本与分数，数据库工具则返回行集证据；两者会在同一轮回答中并列，而非彼此替代。文档证据字段定义见[schemas.py](../../src/wind_agent/schemas.py)，汇合方式见[第 02 章第 6 节](./02-系统架构与完整调用链.md#6-数据控制与证据三条流)。因此，问“规定怎么要求”不能由某条工单状态回答，问“记录中发生了什么”也不能由相似手册段落替代。

## 2. RAG 的六个阶段

当前链路是“加载 → 标题感知切分 → BGE 向量化 → NumPy 索引 → 检索/路由 → 工具证据”。它们的输入、输出和责任如下。

| 阶段 | 确定性职责 | 产物 | 实现依据 |
| --- | --- | --- | --- |
| 1. 加载 | 读取两份 UTF-8 Markdown，标注来源类型并计算内容哈希。 | `SourceDocument` | [loader.py](../../src/wind_agent/rag/loader.py) |
| 2. 切分 | 沿 Markdown 标题维护路径；H3 及更深的叶节点形成块。 | `KnowledgeChunk` | [chunker.py](../../src/wind_agent/rag/chunker.py) |
| 3. 向量化 | 用 BGE 在 CPU 上编码标题路径加正文，并归一化输出。 | `float32` 向量 | [embedder.py](../../src/wind_agent/rag/embedder.py)、[retriever.py](../../src/wind_agent/rag/retriever.py) |
| 4. 索引 | 保存/加载块、向量和清单；搜索时计算向量点积。 | 本地 `npy`、JSON | [index.py](../../src/wind_agent/rag/index.py) |
| 5. 检索与路由 | 执行文档筛选、语义阈值、故障码/条款加分和精确条款优先。 | 有序 `SearchHit` | [index.py](../../src/wind_agent/rag/index.py) |
| 6. 工具证据 | 将命中登记为文档证据；零命中也返回负证据。 | JSON 的 `DocumentEvidence` | [tool.py](../../src/wind_agent/rag/tool.py)、[schemas.py](../../src/wind_agent/schemas.py) |

这里的 Agent 只决定何时调用 `search_knowledge_base`、如何继续取证；上述六步由可测试代码执行，并非模型临时拼出的检索规则。[第 02 章第 4 节](./02-系统架构与完整调用链.md#4-单次问答完整时序)给出了工具调用和证据回流的时序。

索引建立发生在应用装配期的 `ensure_index()`，而查询嵌入、筛选和证据登记发生在工具实际被调用时；因此“已构造检索器”不等同于“每个问题都重算所有文档向量”。[启动装配](../../src/wind_agent/bootstrap.py)与[检索器实现](../../src/wind_agent/rag/retriever.py)分别给出这两个生命周期位置。

## 3. 常规 RAG 组件

下面四个组件构成正常检索流程：文档加载、标题切分、向量化和本地索引。

### 3.1 Markdown Loader 与稳定哈希

`load_source_documents()` 固定接收手册和规程路径，分别标为 `manual`、`regulation`。私有 `_load()` 用 `Path.read_text(encoding="utf-8")` 读取全文，并对**UTF-8 编码后的内容**计算 SHA-256；文件名、路径、类型、原文和十六进制哈希共同组成 `SourceDocument`。[实现](../../src/wind_agent/rag/loader.py)和[UTF-8/哈希单测](../../tests/unit/test_chunker.py)直接覆盖这一行为。

这不是把原文复制进别处，也不是用文件修改时间猜测版本。检索器稍后比较每个文档名对应的内容哈希；正文变化即使路径不变，也会使缓存失配并重建索引（见[特殊处理 4.4](#44-索引缓存失效或损坏)）。资料内容本身仍以[手册](../../Related_files/故障处理手册.md)和[规程](../../Related_files/海上风电机组检修作业与安全管理规程.md)为准。

### 3.2 Markdown 标题感知切分

切分器逐行识别 ATX 标题，维护按层级排序的 `heading_path`。遇到新标题时，先把当前活动块写出，再清除不再属于新标题祖先的层级；正文行累积到当前块。只有当前标题层级为 H3 或更深、路径存在且正文非空时才产生 `KnowledgeChunk`。块 ID 由“文档名 + 完整标题路径”做 SHA-1 后截取 16 位，因此同一文档重复切分的 ID 稳定。[实现](../../src/wind_agent/rag/chunker.py)、[稳定 ID 测试](../../tests/unit/test_chunker.py)。

可把核心状态机概括为：

```text
for line in document:
    if line 是标题:
        flush(当前 H3+ 叶块)       # 先写出上一块
        更新 heading stack
    else:
        累积正文
flush()                              # EOF 也必须写出最后一块
```

每个块保留 `document`、`document_kind`、完整 `heading_path`、末级 `section`、可选 `fault_code` 与正文；因此检索器既可展示上下文路径，也可在第 4.3 节按末级条款做精确路由。[KnowledgeChunk 定义](../../src/wind_agent/schemas.py)、[构块实现](../../src/wind_agent/rag/chunker.py)。标题本身不是单独空块：只有在该叶标题下积累到非空正文时才写出，避免把导航标题当作可回答的证据。

`fault_code` 不是由模型抽取：正则只从标题路径中识别 `12345_SC_` 的五位前缀，供后续精确加分。[chunker.py](../../src/wind_agent/rag/chunker.py)。例如 24002 的“故障处理注意事项”在原资料中确有该标题和安全条件，可在[手册对应段落](../../Related_files/故障处理手册.md#故障处理注意事项)核对。

### 3.3 BGE Embedding 与 CPU 本地缓存

默认模型是 `BAAI/bge-small-zh-v1.5`，并固定在 CPU 上运行；配置默认值见[config.py](../../src/wind_agent/config.py)，加载实现见[embedder.py](../../src/wind_agent/rag/embedder.py)。

文档编码输入不是仅正文：检索器把完整标题路径与正文按换行拼接，交给 `embed_documents()`；查询则用 `embed_query()`。两个方法都请求 `normalize_embeddings=True`、`convert_to_numpy=True`、关闭进度条，并转成 `float32`。[检索器实现](../../src/wind_agent/rag/retriever.py)、[嵌入实现](../../src/wind_agent/rag/embedder.py)。标题带来的上下文有助于区分同名的“注意事项”或“处理要求”，但这只是当前输入构造策略，不应夸大为保证理解业务含义。

### 3.4 NumPy 轻量向量索引

项目没有接入 Chroma 或 FAISS。`LocalVectorIndex` 用 NumPy 保存二维 `float32` 矩阵，向量保存为 `vectors.npy`，块保存为 `chunks.json`，清单保存为 `manifest.json`。[存储与加载实现](../../src/wind_agent/rag/index.py)。在当前两份题目资料的规模下，这种实现让持久化格式、排序和加分规则都直接可读；它不意味着已做大规模索引、并发或性能压测。

构造索引时 `_normalize()` 对每行向量除以 L2 范数，并用 `1e-12` 下限避免零范数除零；搜索前也对查询向量归一化。[index.py](../../src/wind_agent/rag/index.py)。只有在 `q` 和 `d` 都已 L2 归一化时，才有

\[
\operatorname{cosine}(q,d)=q^\mathbin{\cdot}d.
\]

因此代码可用 `self.vectors @ normalized_query` 得到余弦相似度；若去掉任一侧归一化，点积便不再等同余弦。

## 4. RAG 中需要特殊处理的情况

正常向量检索之外，下面五种情况需要额外规则，不能只按相似度从高到低返回结果。

### 4.1 章末条款可能丢失

如果切分器只在遇到下一个同级标题时保存文本，某章最后一个 H3 条款后直接出现 H2 或文件结束时，最后一个条款可能没有被写入索引。当前处理方式是：遇到**任意新标题之前**先保存活动的 H3+ 块，并在文件读取结束后再执行一次 `flush()`。测试核对了规程各章最后的 1.3、2.4、3.3、4.2、5.3、6.5、7.3 条款没有丢失。[切分实现](../../src/wind_agent/rag/chunker.py)、[切分测试](../../tests/unit/test_chunker.py)

### 4.2 本地没有 Embedding 模型缓存

`BgeEmbedder` 首先使用 `local_files_only=True` 尝试读取本地缓存。如果抛出 `OSError`，再允许 Sentence Transformers 按默认方式下载并加载模型；两次都固定使用 CPU。因此首次运行可能联网，后续运行优先复用缓存。[实现](../../src/wind_agent/rag/embedder.py)、[本地优先与回退测试](../../tests/unit/test_embedder.py)

### 4.3 普通语义、故障码和精确条款需要不同路由

普通语义召回的当前门槛是 `MIN_SEMANTIC_SCORE = 0.45`；这是针对当前 BGE 选择和题目资料的经验校准值，不是通用余弦阈值。更换 embedding 模型、资料或任务语言后应重新校准，而不能沿用该数。[常量与筛选实现](../../src/wind_agent/rag/index.py)。

在每个候选块上，代码先应用 `document_filter`（`manual`、`regulation` 或 `all`），再计算如下路由：

| 情况 | 当前规则 | 与低语义分的关系 |
| --- | --- | --- |
| 普通语义命中 | 仅保留基础相似度不低于 `0.45` 的块。 | 低于门槛则丢弃。 |
| 精确故障码 | 请求 `fault_code` 与块元数据相同，加 `0.35`。 | 可越过普通阈值。 |
| 精确条款 | 查询和 `section` 的“第 x.y 条”完全相同，加 `0.20`。 | 可越过普通阈值，并整体排在其他命中之前。 |

以上常量、过滤和排序均来自[index.py](../../src/wind_agent/rag/index.py)。精确条款并非仅“分数略高”：实现将精确条款命中和其他命中分组，先按 `(-score, chunk_id)` 排精确组，再排其余组；因此 `top_k=1` 时精确条款可优先于语义分更高但条款不同的块。[精确条款路由测试](../../tests/unit/test_vector_index.py)。同一测试还覆盖文档过滤、故障码加分、相等分数按 `chunk_id` 稳定打破平局、低语义分普通块被过滤而精确元数据命中保留；覆盖范围以测试输入为限。

条款识别采用“第 + 数字.数字 + 条”的正则并比较提取出的完整编号，不是字符串包含判断；因此请求第 4.1 条不会把第 14.1 条当作精确命中。该反例由[向量索引测试](../../tests/unit/test_vector_index.py)覆盖，解析与比较逻辑见[index.py](../../src/wind_agent/rag/index.py)。故障码路由同样是已规范化的 metadata 相等，而不是仅凭查询文本恰好含有五位数字；输入规范化由[SearchKnowledgeInput](../../src/wind_agent/schemas.py)定义。

### 4.4 索引缓存失效或损坏

清单实际字段为 `model_name`、`embedding_dim`、`source_hashes` 和 `index_version`；当前 `INDEX_VERSION = 2`。[写入实现与常量](../../src/wind_agent/rag/index.py)。`ensure_index()` 只有在缓存可加载、模型名相同、来源哈希字典相同且 `index_version` 等于当前常量时才复用；缺失文件、键缺失或 `ValueError` 均会落入重建路径。[缓存决策实现](../../src/wind_agent/rag/retriever.py)。

加载时还验证向量是非零宽度二维数组、清单维度是正整数且等于向量列数；查询向量宽度不等于索引宽度会抛出错误。[加载/查询校验](../../src/wind_agent/rag/index.py)。`ensure_index()` 会把 `FileNotFoundError`、`KeyError`、`ValueError` 视为不可复用缓存并重建，这涵盖常见的缺文件、缺字段与解析/校验失败；权限、磁盘空间等异常不在该捕获列表内。[缓存决策实现](../../src/wind_agent/rag/retriever.py)。测试已覆盖未变来源复用、索引版本失配重建、清单维度失配、零宽向量与查询维度失配。[检索器测试](../../tests/unit/test_retriever.py)、[索引测试](../../tests/unit/test_vector_index.py)。这些维度与版本场景是已测覆盖；不能据此说所有损坏或 I/O 故障都已测试或可自动恢复。

这里的“版本”是索引格式/构建语义版本，而非模型权重版本号。改动切分、元数据或持久化约定时，维护者需要相应提升 `INDEX_VERSION`，使旧目录走重建；当前代码只比较清单中的整数与常量本身。[retriever.py](../../src/wind_agent/rag/retriever.py)、[index.py](../../src/wind_agent/rag/index.py)。同样，`model_name` 是缓存复用条件，不是对模型文件内容做额外校验；这是源码可见的边界。

### 4.5 零召回也要形成证据

RAG 工具将每个 `SearchHit` 交给证据收集器；若搜索结果为空，不返回空字符串或静默失败，而登记一个 `add_no_match_document(query)` 的结果，再将证据序列化为 JSON 数组。[工具实现](../../src/wind_agent/rag/tool.py)。`DocumentEvidence` 有 `matched: bool = True` 和可选 `query` 字段，故负证据可以明确表达“本次检索没有匹配资料”。[Schema](../../src/wind_agent/schemas.py)。

现有 RAG 工具测试断言零召回时有一个结果，且 `matched=False`、`chunk_id="no-match"`、`document="知识库检索结果"`、`score=0`，并且该证据确实进入收集器。[零召回测试](../../tests/unit/test_rag_tool.py)。这避免应用层把“未找到资料”误当成“工具没有被调用”；它不能证明资料事实不存在，只能证明当前索引与当前请求没有产生命中。

## 5. 一次检索的完整调用链

一次纯文档查询可用下列伪代码概括；参数边界来自 `SearchKnowledgeInput`：`query` 长度 2–500，`top_k` 默认 4、范围 1–6，`fault_code` 会规范为五位前缀。[输入 Schema](../../src/wind_agent/schemas.py)。

```text
Agent → search_knowledge_base(query, filter, fault_code, top_k)
      → retriever.search(request)
          → ensure_index()
              → 清单匹配？载入 : 切块 → 文档向量化 → 保存
          → embed_query(query)
          → index.search(归一化查询、过滤、阈值/boost/条款路由)
      → 每个命中登记 doc-*；无命中登记 no-match
      → JSON 文档证据 → Agent 引用 → 应用层校验本轮引用
```

`search()` 首次使用时才确保索引存在，随后调用查询嵌入和索引搜索；实现见[retriever.py](../../src/wind_agent/rag/retriever.py)。工具在检索前会发出 RAG 事件、检索后收集证据；实现见[tool.py](../../src/wind_agent/rag/tool.py)。Agent 如何把 `doc-*` 引用放入最终回答、应用如何验证引用属于本轮收集器，见[第 02 章第 4 节](./02-系统架构与完整调用链.md#4-单次问答完整时序)。

`top_k` 只是最终截取上限，不会绕过前面的文档过滤、阈值与精确路由；调用者即使请求上限 6，也只能得到通过这些规则的块。[SearchKnowledgeInput](../../src/wind_agent/schemas.py)、[index 搜索实现](../../src/wind_agent/rag/index.py)。当需要同时判断工单事实和规程时，Agent 应分别调用数据库工具与本工具，并以两类本轮证据支持复合结论；不应把文档检索当作数据库查询的后备猜测。[第 02 章典型调用链](./02-系统架构与完整调用链.md#5-四类典型问题调用链)。

## 6. 测试、面试表达与追问

本章所述实现由五组离线单测分别覆盖：加载/切块及章末条款、索引排序与校验、缓存复用/版本重建及业务主题检索、BGE 本地优先与 `OSError` 回退、以及零召回负证据。[test_chunker.py](../../tests/unit/test_chunker.py)、[test_vector_index.py](../../tests/unit/test_vector_index.py)、[test_retriever.py](../../tests/unit/test_retriever.py)、[test_embedder.py](../../tests/unit/test_embedder.py)、[test_rag_tool.py](../../tests/unit/test_rag_tool.py)。它们使用替身 embedding 或 monkeypatch，不代表已对真实模型的所有召回质量做验收。

验证时应把“实现存在”与“测试覆盖”分开说：例如源码已经写明本地优先、清单失配重建和零召回证据；对应单测分别以构造调用序列、篡改清单和空检索器来检验这些可控场景。测试不会访问真实 BGE 服务，也不评估阈值在未知文档、不同语言或真实生产负载下的效果。[嵌入测试](../../tests/unit/test_embedder.py)、[检索器测试](../../tests/unit/test_retriever.py)、[RAG 工具测试](../../tests/unit/test_rag_tool.py)。这一区分比“测试过所以完全可靠”更符合当前交付边界。

**45 秒表述。** “我把结构化记录和长文档分治：数据库走只读参数化查询，手册和规程走本地 RAG。RAG 读取 UTF-8 文档并按内容 SHA-256 管理来源版本，按标题路径切成可引用块；用 CPU 上的 `BAAI/bge-small-zh-v1.5` 本地优先编码，再用 NumPy 保存归一化向量。检索有文档过滤、0.45 语义门槛、故障码和精确条款路由；缓存由来源哈希、模型名、`INDEX_VERSION` 和维度共同保护。即使零命中也会返回 `matched=False` 的结构化证据，所以系统能区分没有匹配资料和没有调用工具。”

**为什么不直接全量塞给模型？** 当前实现只把命中块及其标题路径作为文档证据返回，能保持上下文聚焦并定位来源；切块和工具路径见[chunker.py](../../src/wind_agent/rag/chunker.py)、[tool.py](../../src/wind_agent/rag/tool.py)。这降低无关上下文，并不保证模型结论天然正确。

**为什么不用向量数据库？** 当前资料只有两份，代码选择 NumPy 的数组和 JSON/NPY 持久化，换来可读的规则和较小依赖面；当前没有 Chroma/FAISS 实现，也没有据此宣称可扩展性结论。[index.py](../../src/wind_agent/rag/index.py)。

**阈值为何是 0.45？** 它是当前 BGE 与题目资料下的代码常量；精确故障码、精确条款有明确的 metadata 路由。换模型或语料需用目标查询集重测并重新校准，不能把 0.45 当作余弦相似度的普适标准。[index.py](../../src/wind_agent/rag/index.py)。

**零命中是否等于“没有这条规定”？** 不等于；它只说明这次请求没有从当前索引取到匹配块。正确输出是“现有资料未匹配，需要补充资料或现场核实”，而非由模型补写结论。[RAG 工具测试](../../tests/unit/test_rag_tool.py)、[规程第 1.2 条](../../Related_files/海上风电机组检修作业与安全管理规程.md#第-12-条-证据原则)。
