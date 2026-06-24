# Image that runs benchmark.py / analyze_lift.py against an Ollama server.
# Ollama itself runs in its own container (see docker-compose.yml); this image
# only holds the Python code + dependencies.
FROM python:3.12-slim

# opencv-python needs these shared libs at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY analyze_lift.py benchmark.py ./
COPY data ./data

# OLLAMA_HOST tells the ollama python client where the server is; overridden by
# docker-compose to point at the ollama service.
ENV OLLAMA_HOST=http://ollama:11434
ENV PYTHONUNBUFFERED=1

CMD ["python", "benchmark.py"]
