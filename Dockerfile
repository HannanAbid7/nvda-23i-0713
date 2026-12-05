# NVDA market intelligence service: API + in-process agent (also used for `mlflow server`).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src:/app

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# Non-root runtime user. Volume mount points are created and owned here so named
# volumes inherit writable ownership on first creation.
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /evidence /models /mlflow /data \
    && chown app:app /evidence /models /mlflow /app

COPY --chown=app:app . .

USER app
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "nvda.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
