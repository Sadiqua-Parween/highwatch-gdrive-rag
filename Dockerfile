FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py .
COPY connectors/ connectors/
COPY processing/ processing/
COPY embedding/ embedding/
COPY search/ search/
COPY api/ api/

RUN mkdir -p data

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
