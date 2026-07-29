# Hugging Face Spaces (Docker) — must listen on port 7860
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# writable dir for embedded Qdrant on Spaces
RUN mkdir -p /data/qdrant && chmod -R 777 /data
ENV QDRANT_PATH=/data/qdrant

EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
