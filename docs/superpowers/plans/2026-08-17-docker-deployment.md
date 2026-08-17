# Docker Deployment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a reproducible, non-root Docker deployment that an Ubuntu 24.04 x86_64 server can build and start with `docker compose up -d --build`.

**Architecture:** A multi-stage Python 3.11.15 image builds wheels separately from the runtime layer, then runs the existing Streamlit application as an unprivileged user. Docker Compose injects secrets at runtime, publishes port 8501, persists the RAG index and Hugging Face cache in named volumes, and exposes Streamlit's health endpoint.

**Tech Stack:** Docker Engine, Docker Compose v2, `python:3.11.15-slim-bookworm`, Python packaging via `pyproject.toml`, Streamlit.

## Global Constraints

- Target platform is Ubuntu 24.04 on x86_64 with Docker Engine and Docker Compose v2.
- Use Python 3.11.15 and preserve the project's `>=3.11,<3.12` requirement.
- The server clones source from GitHub and builds locally; do not add GHCR or CI publishing.
- Keep `DEEPSEEK_API_KEY` out of Git history and image layers; inject it only through Compose runtime environment variables.
- Publish container port `8501`, with host port `${APP_PORT:-8501}`.
- Persist `/app/data/rag_index` and `/home/windagent/.cache/huggingface` with named volumes.
- Run the application as a non-root `windagent` user.
- Keep SQLite and Markdown source materials in the image; updating them requires rebuilding the image.
- Do not add Nginx, TLS, domains, authentication, or production orchestration in this change.
- Configuration-test exception approved on 2026-08-17: verify Docker artifacts through Compose parsing, image build, container inspection, mounts, and HTTP health rather than source-text assertions.

---

## File Map

- `Dockerfile`: build runtime dependencies, create the non-root user, copy application assets, define the Streamlit command and health check.
- `compose.yaml`: define runtime configuration, port mapping, health policy, restart behavior, and persistent volumes.
- `.dockerignore`: exclude secrets, VCS data, local environments, test artifacts, docs, and generated indexes from the build context.
- `.env.example`: document the four supported deployment variables without containing a real secret.
- `README.md`: document local verification and Ubuntu deployment, upgrade, logging, stopping, and cache-removal procedures.

### Task 1: Container Build and Compose Contract

**Files:**
- Create: `Dockerfile`
- Create: `compose.yaml`
- Create: `.dockerignore`
- Create: `.env.example`

**Interfaces:**
- Consumes: project metadata in `pyproject.toml`, the package under `src/wind_agent`, `.streamlit/config.toml`, and input materials under `Related_files`.
- Produces: image `offshore-wind-maintenance-agent:local`; Compose service `app`; environment variables `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL`, `EMBEDDING_MODEL`, and `APP_PORT`; named volumes `rag_index` and `huggingface_cache`.

- [ ] **Step 1: Create the multi-stage Dockerfile**

Create `Dockerfile`:

```dockerfile
FROM python:3.11.15-slim-bookworm AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

COPY pyproject.toml README.md ./
COPY src ./src

RUN python -m pip wheel --wheel-dir /wheels .


FROM python:3.11.15-slim-bookworm AS runtime

ARG APP_UID=10001

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/windagent/.cache/huggingface

RUN groupadd --gid "${APP_UID}" windagent \
    && useradd --uid "${APP_UID}" --gid windagent --create-home --shell /usr/sbin/nologin windagent

WORKDIR /app

COPY --from=builder /wheels /wheels
RUN python -m pip install --no-cache-dir /wheels/* \
    && rm -rf /wheels

COPY --chown=windagent:windagent src ./src
COPY --chown=windagent:windagent Related_files ./Related_files
COPY --chown=windagent:windagent .streamlit ./.streamlit

RUN mkdir -p /app/data/rag_index /home/windagent/.cache/huggingface \
    && chown -R windagent:windagent /app /home/windagent

USER windagent

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=5)"]

CMD ["python", "-m", "streamlit", "run", "src/wind_agent/ui/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
```

- [ ] **Step 2: Create the Compose service**

Create `compose.yaml`:

```yaml
name: offshore-wind-agent

services:
  app:
    build:
      context: .
      dockerfile: Dockerfile
    image: offshore-wind-maintenance-agent:local
    init: true
    restart: unless-stopped
    ports:
      - "${APP_PORT:-8501}:8501"
    environment:
      DEEPSEEK_API_KEY: "${DEEPSEEK_API_KEY:?Set DEEPSEEK_API_KEY in .env}"
      DEEPSEEK_MODEL: "${DEEPSEEK_MODEL:-deepseek-v4-flash}"
      EMBEDDING_MODEL: "${EMBEDDING_MODEL:-BAAI/bge-small-zh-v1.5}"
      HF_HOME: /home/windagent/.cache/huggingface
    volumes:
      - rag_index:/app/data/rag_index
      - huggingface_cache:/home/windagent/.cache/huggingface
    healthcheck:
      test:
        - CMD
        - python
        - -c
        - "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=5)"
      interval: 30s
      timeout: 10s
      start_period: 60s
      retries: 5

volumes:
  rag_index:
  huggingface_cache:
```

- [ ] **Step 3: Create the safe environment template**

Create `.env.example`:

```dotenv
# Copy this file to .env and replace only the placeholder secret.
DEEPSEEK_API_KEY=replace-with-your-deepseek-api-key
DEEPSEEK_MODEL=deepseek-v4-flash
EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
APP_PORT=8501
```

- [ ] **Step 4: Limit the Docker build context**

Create `.dockerignore`:

```gitignore
.git
.github
.worktrees
.vscode
.env
.env.*
.venv
__pycache__
**/__pycache__
.pytest_cache
.ruff_cache
.mypy_cache
*.py[cod]
.coverage
htmlcov
*.egg-info
dist
build
data/index
data/rag_index
docs
tests
```

- [ ] **Step 5: Run the existing offline suite and repository checks**

Run:

```powershell
pytest
git check-ignore .env
git diff --check
```

Expected: the full offline suite passes with the live evaluation excluded; `git check-ignore .env` prints `.env`; `git diff --check` exits 0. Docker-specific behavior is verified in Task 3.

- [ ] **Step 6: Commit the container artifacts**

```powershell
git add Dockerfile compose.yaml .dockerignore .env.example
git commit -m "build: add Docker deployment"
```

### Task 2: Deployment Documentation

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: the `app` service, variables, volumes, port, and health endpoint defined in Task 1.
- Produces: operator commands for Windows validation and Ubuntu 24.04 deployment, upgrade, inspection, stop, and explicit cache removal.

- [ ] **Step 1: Add the Docker deployment section after the existing Run section**

Insert this content into `README.md` after the existing native Streamlit run instructions:

````markdown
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

当 `docker compose ps` 显示服务为 `healthy` 后，访问 `http://服务器IP:8501`。也可在服务器本机检查健康端点：

```bash
curl -fsS http://127.0.0.1:8501/_stcore/health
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
````

- [ ] **Step 2: Verify documentation matches the Compose contract**

Run:

```powershell
rg -n "docker compose up -d --build|DEEPSEEK_API_KEY|/_stcore/health|docker compose down --volumes" README.md
git diff --check
```

Expected: each documented deployment command or value is found and `git diff --check` exits 0.

- [ ] **Step 3: Commit the deployment documentation**

```powershell
git add README.md
git commit -m "docs: explain Docker deployment"
```

### Task 3: Local Docker Validation

**Files:**
- Verify only: `Dockerfile`, `compose.yaml`, `.env.example`, `.dockerignore`, `README.md`

**Interfaces:**
- Consumes: a running Docker daemon, Docker Compose v2, network access for Python dependencies and the embedding model, and a non-secret test value for configuration parsing.
- Produces: fresh evidence for Compose validity, image build success, non-root execution, persistent volume mounts, and HTTP health.

- [ ] **Step 1: Confirm the Docker daemon and Compose plugin are available**

Run:

```powershell
docker version
docker compose version
docker info
```

Expected: both client and server versions are shown; Compose reports v2; `docker info` exits 0. If the daemon or plugin is unavailable, repair or start the local Docker installation before continuing and record the exact blocker if the machine does not permit that change.

- [ ] **Step 2: Validate Compose interpolation without storing a real secret**

Run:

```powershell
$env:DEEPSEEK_API_KEY = "docker-config-test-only"
docker compose config --quiet
Remove-Item Env:DEEPSEEK_API_KEY
```

Expected: `docker compose config --quiet` exits 0 and produces no expanded secret output.

- [ ] **Step 3: Build the Linux x86_64 image**

Run:

```powershell
docker build --platform linux/amd64 --tag offshore-wind-maintenance-agent:test .
```

Expected: build exits 0 and tags `offshore-wind-maintenance-agent:test`.

- [ ] **Step 4: Verify the image runs as a non-root user**

Run:

```powershell
docker run --rm --entrypoint id offshore-wind-maintenance-agent:test
```

Expected: output contains `uid=10001(windagent)` and does not contain `uid=0(root)`.

- [ ] **Step 5: Start the Compose service with a non-secret configuration test value**

Run:

```powershell
$env:DEEPSEEK_API_KEY = "docker-runtime-test-only"
docker compose up -d --build
docker compose ps
```

Expected: the container starts and initially reports `health: starting` while Python and Streamlit initialize. Embedding model download and index creation are deferred until the first question.

- [ ] **Step 6: Wait for and verify Streamlit health**

Poll without exposing environment variables:

```powershell
docker compose ps
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8501/_stcore/health
docker compose logs --tail 100 app
```

Expected: Compose reports `healthy`; the HTTP request returns status 200 and body `ok`; logs contain no startup traceback.

- [ ] **Step 7: Verify persistent volume mounts**

Run:

```powershell
$containerId = docker compose ps -q app
docker inspect $containerId --format '{{range .Mounts}}{{println .Destination}}{{end}}'
Remove-Variable containerId
```

Expected: output includes `/app/data/rag_index` and `/home/windagent/.cache/huggingface`.

- [ ] **Step 8: Stop the validation service without deleting volumes and clear the temporary variable**

Run:

```powershell
docker compose down
Remove-Item Env:DEEPSEEK_API_KEY
```

Expected: the test container and network stop; named volumes remain for reuse; the process-scoped test variable is removed.

- [ ] **Step 9: Run final repository verification**

Run:

```powershell
pytest
git diff --check
git status --short --branch
```

Expected: the full offline suite passes, whitespace validation exits 0, and the status contains only intentional plan bookkeeping if it has not yet been committed.

## Completion Checklist

- Task 1 covers the pinned multi-stage image, non-root user, secrets, port, volumes, restart policy, and health check.
- Task 2 covers local and Ubuntu operations without adding out-of-scope reverse proxy or registry instructions.
- Task 3 proves Compose parsing, Linux/amd64 buildability, non-root runtime, HTTP health, mounts, cleanup behavior, and regression safety.
