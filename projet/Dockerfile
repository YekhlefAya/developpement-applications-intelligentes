# Image de service Olist Delay : code + dépendances figées, sans données ni modèles ni secrets.
# Construire : docker build -t olist-delay:0.1.0 .

FROM python:3.11-slim

WORKDIR /app

# Dépendances d'abord pour profiter du cache Docker
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# Code ensuite
COPY olist_delay ./olist_delay
COPY ui ./ui
COPY .streamlit ./.streamlit

# Dossiers montés en volumes au lancement
ENV OLIST_MODELS_DIR=/app/models \
    OLIST_PROCESSED_PATH=/app/data/processed/orders_features.parquet \
    OLIST_LOG_DIR=/app/logs \
    OLIST_CORPUS_DIR=/app/corpus \
    OLIST_INDEX_DIR=/app/index

EXPOSE 8000
CMD ["uvicorn", "olist_delay.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
