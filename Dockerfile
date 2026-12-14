FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=9999 \
    RAPHI_REACT_LOOP=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --upgrade pip \
    && pip install -r /app/backend/requirements.txt

COPY . /app

# Run as a non-root user. /app/data is a mounted volume (SEC data, citation index,
# per-user sign-in store), so the image carries no data or secrets.
RUN useradd --create-home --uid 10001 raphi \
    && mkdir -p /app/data /app/.model_cache /app/.raphi_audit /app/.raphi_memory \
    && chown -R raphi:raphi /app/data /app/.model_cache /app/.raphi_audit /app/.raphi_memory
ENV RAPHI_USERS_FILE=/app/data/.secrets/raphi_users.json \
    RAPHI_COOKIE_SECURE=1 \
    RAPHI_REQUIRE_USER_STORE=1
USER raphi

EXPOSE 9999

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9999/api/health', timeout=3).read()"

CMD ["uvicorn", "backend.raphi_server:app", "--host", "0.0.0.0", "--port", "9999"]
