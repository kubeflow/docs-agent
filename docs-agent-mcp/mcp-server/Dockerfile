FROM python:3.11-slim

WORKDIR /app

COPY mcp-server/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pipelines/utils/repo_catalog.py pipelines/utils/repositories.yaml ./
COPY mcp-server/*.py ./

ENV PORT=8000

EXPOSE 8000

CMD ["python", "server.py"]
