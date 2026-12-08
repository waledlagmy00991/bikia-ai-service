FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/cache/huggingface \
    WHISPER_CACHE_DIR=/cache/huggingface/whisper \
    WHISPER_MODEL_SIZE=turbo \
    WHISPER_DEVICE=cuda \
    WHISPER_COMPUTE_TYPE=float16 \
    WHISPER_PRELOAD=true \
    LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib

WORKDIR /app

COPY requirements-gpu.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements-gpu.txt
COPY app ./app
COPY models ./models
RUN mkdir -p data /cache/huggingface/whisper

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
