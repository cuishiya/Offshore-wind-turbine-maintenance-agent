FROM python:3.11.15-slim-bookworm AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch==2.13.0+cpu" \
    && python -m pip install .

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
COPY --from=builder /usr/local /usr/local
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
