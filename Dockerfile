FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN useradd --create-home --shell /bin/bash appuser

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir . && chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["epi-benchmark"]
CMD ["--output-dir", "/tmp/results", "--n-samples", "1000"]
