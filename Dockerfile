# ---- 阶段1：依赖安装 ----
FROM python:3.12-slim AS builder

RUN sed -i 's|deb.debian.org|mirrors.aliyun.com|g' /etc/apt/sources.list.d/debian.sources && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
        libssl-dev \
        libcurl4-openssl-dev \
        libgeos-dev \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /install

COPY requirements.txt .

RUN uv pip install --system --no-cache -i https://mirrors.aliyun.com/pypi/simple -r requirements.txt

# ---- 阶段2：运行镜像 ----
FROM python:3.12-slim

RUN sed -i 's|deb.debian.org|mirrors.aliyun.com|g' /etc/apt/sources.list.d/debian.sources && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        poppler-utils \
        libgomp1 \
        libssl3 \
        libcurl4 \
        libgeos-c1v5 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

WORKDIR /app

COPY src/ src/

ENV PYTHONPATH=/app/src

EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
