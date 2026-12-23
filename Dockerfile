FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 XRAG_DATA_DIR=/app/data HF_HOME=/app/model-cache
RUN useradd --create-home --uid 10001 appuser
COPY requirements.txt requirements-lock.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 && pip install --no-cache-dir -r requirements.txt -c requirements-lock.txt
COPY backend ./backend
RUN mkdir -p /app/data /app/model-cache && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK --start-period=60s --interval=30s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--log-level", "info"]
