# Reproducible environment for the analysis and the notebooks.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=1

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends make \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt "jupyterlab>=4,<5"
COPY . .

# Non-root user for least privilege.
RUN useradd --create-home analyst && chown -R analyst /app
USER analyst

CMD ["make", "all"]
