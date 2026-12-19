FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/home/voicebotapp/.cache/huggingface
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 10001 voicebotapp \
    && mkdir -p /app/data /home/voicebotapp/.cache/huggingface \
    && chown -R voicebotapp:voicebotapp /app/data /home/voicebotapp/.cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY audio_processing/ audio_processing/
RUN python -m audio_processing.voice_model && chown -R voicebotapp:voicebotapp .voice-models
COPY main.py .
COPY services/ services/
COPY static/ static/
USER voicebotapp
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=480s --retries=4 \
    CMD ["python","-c","from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/ready',timeout=3).close()"]
CMD ["python","main.py"]
