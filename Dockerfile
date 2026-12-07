FROM python:3.12-slim

# LightGBM requires libgomp1 (OpenMP runtime) on Debian/Ubuntu slim images
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (UID 1000) and owned /app directory required by Hugging Face Spaces
RUN useradd -m -u 1000 user \
    && mkdir -p /app \
    && chown user:user /app
USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /app

COPY --chown=user requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=user app /app/app
COPY --chown=user static /app/static
COPY --chown=user run.py /app/run.py

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
