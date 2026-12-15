FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright

WORKDIR /app

# System libraries required by opencv-python-headless, video codecs, and crisp PDF fonts
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    ffmpeg \
    fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && playwright install --with-deps chromium

COPY api.py aman_config.py excel_logger.py index_rag.py pdf_report.py \
     pipeline1_ingestion.py pipeline2_rag.py pipeline3_fusion.py logo.png ./
COPY aman/ ./aman/
COPY rag-only/ ./rag-only/

EXPOSE 8080

# Single worker preserves in-memory _sessions and thread-safe excel_logger lock
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1 --timeout-keep-alive 180"]
