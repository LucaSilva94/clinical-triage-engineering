FROM python:3.13-slim

# o StringNormalizer do ONNX (remoção de stopwords) exige o locale en_US.UTF-8
RUN apt-get update && apt-get install -y --no-install-recommends locales \
    && sed -i 's/^# en_US.UTF-8/en_US.UTF-8/' /etc/locale.gen && locale-gen \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1

# uv e seu cache só existem durante o build (não vão para a imagem)
# dependências primeiro: esta camada só é refeita quando pyproject/uv.lock mudam
COPY pyproject.toml uv.lock ./
RUN --mount=from=ghcr.io/astral-sh/uv:0.12.9,source=/uv,target=/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-install-project

# código, modelo e nomes das classes (gere o modelo antes do build, ver README)
COPY README.md ./
COPY src/ src/
COPY models/model.onnx models/model.json models/
COPY data/medical_tc_labels.csv data/
RUN --mount=from=ghcr.io/astral-sh/uv:0.12.9,source=/uv,target=/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups

RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"

CMD ["uvicorn", "clinical_triage_engineering.api:app", "--host", "0.0.0.0", "--port", "8000"]
