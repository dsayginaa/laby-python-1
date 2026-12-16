FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md requirements-lock.txt ./
COPY src ./src
COPY data ./data
RUN python -m pip install --no-cache-dir -r requirements-lock.txt \
    && python -m pip install --no-cache-dir --no-deps .

ENV LAB1_HOST=0.0.0.0
ENV LAB1_PORT=8000
ENV LAB1_DB_PATH=/data/lab3.sqlite
RUN mkdir -p /data
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=2)"
CMD ["lab1-api"]
