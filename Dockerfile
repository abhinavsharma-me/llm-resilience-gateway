FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY config ./config
RUN pip install --no-cache-dir ".[server,yaml,redis,otel]"
EXPOSE 8080
CMD ["uvicorn", "llm_gateway.server.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
