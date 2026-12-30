FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so this layer is reused until a requirements file changes.
# Build with --build-arg INSTALL_EVAL=true to add DeepEval and RAGAS (a much larger image).
COPY requirements.txt requirements-dashboard.txt requirements-eval.txt ./
ARG INSTALL_EVAL=false
RUN pip install -r requirements-dashboard.txt \
    && if [ "$INSTALL_EVAL" = "true" ]; then pip install -r requirements-eval.txt; fi

COPY backend ./backend
COPY connectors ./connectors
COPY database ./database
COPY evaluation ./evaluation
COPY dashboard ./dashboard
COPY scripts ./scripts
COPY data ./data
COPY ci ./ci

# Run as an unprivileged user; the database lives in /data, which compose mounts as a volume.
RUN useradd --create-home --uid 10001 app && mkdir /data && chown app:app /data
USER app
ENV EVAL_DATABASE_URL=sqlite:////data/evalharness.db
VOLUME /data

EXPOSE 8000 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

# One worker on purpose: the Prometheus counters live in the process.
CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
