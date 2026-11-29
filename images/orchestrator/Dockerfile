FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt && useradd -m -u 1001 guardrails
COPY src /app/src
USER 1001
EXPOSE 8080
CMD ["python", "-m", "guardrails.main"]
