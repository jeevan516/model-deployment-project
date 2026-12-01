# Hugging Face Space (Docker SDK): the public demo. Built from the folder that
# scripts/deploy_space.py assembles: app/, the three src modules serving needs, demo_bundle/.
FROM python:3.13.17-slim-bookworm

RUN useradd --create-home --uid 1000 user
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user app ./app
COPY --chown=user src ./src
COPY --chown=user demo_bundle ./demo_bundle

USER user
ENV MODEL_PATH=/app/demo_bundle/model.skops \
    DEMO_BUNDLE=/app/demo_bundle \
    PYTHONUNBUFFERED=1
EXPOSE 7860
HEALTHCHECK --interval=60s --timeout=10s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/api/ready', timeout=8)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--forwarded-allow-ips", "*"]
