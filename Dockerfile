# syntax=docker/dockerfile:1
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.txt constraints.txt ./
RUN pip install -r requirements.txt -c constraints.txt
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PATH="/opt/venv/bin:$PATH" \
    SUMMARIZER_DATA_DIR=/data SUMMARIZER_CACHE_DIR=/data/cache HF_HOME=/data/hf
RUN useradd --system --create-home --uid 10001 app && mkdir -p /data && chown app /data
COPY --from=builder /opt/venv /opt/venv
WORKDIR /srv
COPY --chown=app api ./api
COPY --chown=app app ./app
COPY --chown=app configs ./configs
USER app
EXPOSE 8000 7860
VOLUME /data
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status==200 else 1)"
# Default: the API. For the UI: docker run ... python -m app.main  (HOST=0.0.0.0)
CMD ["uvicorn", "api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
