FROM python:3.11-slim

WORKDIR /app
ENV MODEL_NAME=Qwen/Qwen2.5-0.5B-Instruct
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir "torch>=2.6" --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY main.py model.py retrieval.py ./
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 7860
# Keep one worker so source lookup IDs and model weights stay in the same process.
CMD ["sh", "-c", "exec uvicorn main:app --host 0.0.0.0 --port \"${PORT:-7860}\""]
