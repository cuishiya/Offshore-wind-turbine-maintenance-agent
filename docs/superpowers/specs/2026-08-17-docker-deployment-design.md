# 海上风电机组维检 Agent Docker 部署设计

## 目标

为项目提供适用于 Ubuntu 24.04 x86_64 云服务器的 Docker 部署配置。部署者从 GitHub 克隆仓库后，使用 `docker compose up -d --build` 构建并启动应用；DeepSeek 密钥不进入镜像或版本控制。

## 部署边界

- 目标平台：Ubuntu 24.04、x86_64、Docker Engine 与 Docker Compose v2。
- Python 版本：3.11，与项目 `>=3.11,<3.12` 的约束一致。
- 对外服务：Streamlit HTTP，容器端口 `8501`，宿主机端口默认 `8501`。
- 本次不引入域名、TLS、Nginx、自动发布或容器镜像仓库。
- 云服务器直接从 GitHub 克隆源码并在本地构建镜像。

## 镜像设计

采用多阶段 `python:3.11.15-slim-bookworm` 构建：构建阶段生成项目及依赖 wheel，运行阶段只安装运行依赖和复制应用源码、`.streamlit` 配置及 `Related_files` 业务资料。镜像以非 root 用户运行，并通过环境变量关闭 Python 字节码写入、启用无缓冲输出。

容器启动命令显式将 Streamlit 绑定到 `0.0.0.0:8501`，启用 headless 模式。SQLite 数据库由应用继续以只读方式打开；Markdown 与 SQLite 原始资料随镜像发布，更新资料需要重新构建镜像。

## Compose 设计

`compose.yaml` 定义单个应用服务：

- 使用仓库根目录的 `Dockerfile` 本地构建。
- 通过 `${DEEPSEEK_API_KEY}` 注入必填密钥；模型名和 embedding 模型提供现有默认值并允许覆盖。
- 通过 `${APP_PORT:-8501}:8501` 支持覆盖宿主机端口。
- 使用 `unless-stopped` 重启策略和 `init: true` 处理容器信号及子进程。
- 使用 Streamlit `/_stcore/health` 端点执行健康检查，并为 Python 与 Streamlit 进程初始化设置启动宽限期。该检查不触发惰性加载的应用对象。

Compose 使用两个 named volumes：

- `rag_index` 挂载到 `/app/data/rag_index`，持久化 chunks、向量与 manifest。
- `huggingface_cache` 挂载到容器用户的 Hugging Face 缓存目录，避免重建或重启时重复下载模型。

## 配置与密钥

仓库提供只含占位符和安全默认值的 `.env.example`。用户在本机或服务器复制为 `.env`，填入真实 `DEEPSEEK_API_KEY`；现有 `.gitignore` 已忽略 `.env`。Docker 构建上下文通过 `.dockerignore` 排除 Git 元数据、虚拟环境、测试缓存、运行时索引、密钥文件和无关文档产物。

真实密钥不得写入 `Dockerfile`、`compose.yaml`、镜像层、README 示例值或 Git 提交。

## 数据流与首次启动

1. Compose 构建应用镜像并创建 named volumes。
2. 容器启动 Streamlit，应用读取镜像中的 SQLite 与 Markdown 资料。
3. 首次提问触发缓存的应用对象构建，Sentence Transformers 下载 `BAAI/bge-small-zh-v1.5` 到缓存卷。
4. 应用在索引卷中生成 RAG 索引；后续重启复用缓存与索引。
5. 用户请求由 Streamlit 转交给现有应用服务，并使用环境变量中的 DeepSeek 配置调用模型。

首次启动依赖容器能够访问 Hugging Face；正常问答还要求能够访问 DeepSeek API。下载或 API 网络问题通过容器日志暴露，不在容器配置中静默忽略。

## 健康检查与故障处理

健康检查仅验证 Streamlit Web 进程能够响应，不发起付费模型调用。容器状态、日志和配置分别通过 `docker compose ps`、`docker compose logs` 和 `docker compose config` 检查。

若首次提问时模型下载失败，页面与容器日志应保留可诊断结果；修复网络后再次提问或重启服务即可复用已下载的缓存内容。部署文档会给出构建、启动、查看日志、升级和停止命令。

## 验证策略

- 运行现有离线测试，确保 Docker 文件未破坏应用逻辑。
- 构建 Docker 镜像并确认构建命令成功退出。
- 使用不含真实密钥的测试变量执行 `docker compose config`，验证 Compose 插值和结构。
- 启动容器，检查 `docker compose ps` 的健康状态并请求 `http://127.0.0.1:8501/_stcore/health`。
- 检查容器实际用户不是 root，且两个持久卷按预期挂载。
- 不将真实 DeepSeek API 调用作为基础容器健康验收条件；如用户提供可用密钥，可另行执行 live evaluation。

## 文件变更

- 新增 `Dockerfile`：多阶段构建、非 root 运行、启动命令与健康检查。
- 新增 `compose.yaml`：服务、端口、环境变量、持久卷及重启策略。
- 新增 `.dockerignore`：限制构建上下文并排除敏感文件。
- 新增 `.env.example`：部署变量模板。
- 修改 `README.md`：增加 Docker 本机验证与 Ubuntu 服务器部署说明。
- 保持 `.streamlit/config.toml` 不变；容器所需的绑定地址、端口和 headless 参数由启动命令显式设置。

## 完成标准

仓库在具备 Docker Engine、Compose v2 和互联网访问的 Ubuntu 24.04 x86_64 服务器上，可在配置 `.env` 后通过 `docker compose up -d --build` 启动；应用健康检查通过，RAG 索引与模型缓存可跨容器重建保留，Git 历史与镜像中不包含真实密钥。
