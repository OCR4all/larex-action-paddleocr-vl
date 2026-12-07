# PaddleOCR training code
FROM busybox:1.37 AS paddleocr-source

ARG PADDLEOCR_VERSION=3.8.0
ADD --checksum=sha256:69bf8f1e91b9acde40e0401d0a756d1f4e09b49cb980ae5308c2c9763fa04ba4 \
    https://github.com/PaddlePaddle/PaddleOCR/archive/refs/tags/v${PADDLEOCR_VERSION}.tar.gz /tmp/paddleocr.tar.gz
RUN mkdir -p /opt/PaddleOCR \
    && tar -xzf /tmp/paddleocr.tar.gz -C /opt/PaddleOCR --strip-components=1 \
        "PaddleOCR-${PADDLEOCR_VERSION}/ppocr" "PaddleOCR-${PADDLEOCR_VERSION}/tools" \
        "PaddleOCR-${PADDLEOCR_VERSION}/configs" "PaddleOCR-${PADDLEOCR_VERSION}/LICENSE"


# Dependency stage
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.9.17 /uv /uvx /bin/

ARG FLAVOR=cpu

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy
ENV UV_NO_CACHE=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential libglib2.0-0 libgl1 libgomp1 git \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project --extra "${FLAVOR}" --extra train

COPY src ./src
RUN uv sync --frozen --no-dev --no-editable --extra "${FLAVOR}" --extra train


# Runtime stage
FROM python:3.12-slim

ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PADDLE_PDX_CACHE_HOME=/models
ENV PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin larex-action \
    && install -d -o 10001 -g 10001 /models

COPY --from=builder /opt/venv /opt/venv
COPY --from=paddleocr-source /opt/PaddleOCR /opt/PaddleOCR

USER 10001:10001
EXPOSE 9000
VOLUME /models
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9000/health', timeout=4)"]
CMD ["uvicorn", "larex_action:app", "--host", "0.0.0.0", "--port", "9000"]
