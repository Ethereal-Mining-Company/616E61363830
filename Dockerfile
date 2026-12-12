FROM python:3.11-slim
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY config.yaml .
COPY data/ ./data/
COPY src/ ./src/

RUN pip install -e .
RUN python src/models/train_factory.py

EXPOSE 8000
ENV PYTHONPATH=/app/src

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
