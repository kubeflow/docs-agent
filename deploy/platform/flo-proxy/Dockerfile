FROM python:3.12.12-slim@sha256:f3fa41d74a768c2fce8016b98c191ae8c1bacd8f1152870a3f9f87d350920b7c
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY flo_decision/ flo_decision/
COPY deploy/platform/flo-proxy/flo_runtime_proxy.py .
USER 10001:10001
EXPOSE 8080
CMD ["python", "flo_runtime_proxy.py"]
