FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt "bittensor>=11"
COPY syndrome ./syndrome
COPY neurons ./neurons
COPY scripts ./scripts

ENV PYTHONUNBUFFERED=1
CMD ["python", "neurons/validator.py", "--help"]
