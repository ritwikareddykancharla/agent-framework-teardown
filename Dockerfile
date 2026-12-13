# Not built or run during this project (no Docker on the build machine). Serves the API and UI.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.8 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock README.md LICENSE Makefile ./
COPY src ./src
COPY bench ./bench
COPY ui ./ui
RUN apt-get update && apt-get install -y --no-install-recommends make && rm -rf /var/lib/apt/lists/* \
    && make setup
EXPOSE 8012
CMD ["uv", "run", "--no-sync", "uvicorn", "teardown.api:app", "--host", "0.0.0.0", "--port", "8012"]
