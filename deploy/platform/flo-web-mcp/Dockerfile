FROM python:3.12.12-slim@sha256:f3fa41d74a768c2fce8016b98c191ae8c1bacd8f1152870a3f9f87d350920b7c
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp
WORKDIR /app
RUN pip install --no-cache-dir fastmcp==3.4.2 httpx==0.28.1
COPY flo_decision/ flo_decision/
COPY deploy/platform/flo-web-mcp/server.py .
USER 10001:10001
EXPOSE 8000
CMD ["python", "server.py"]
