FROM python:3.14-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src \
    MPLCONFIGDIR=/tmp/matplotlib NUMBA_CACHE_DIR=/tmp/numba
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN useradd --create-home --uid 10001 app
COPY --chown=app:app src ./src
COPY --chown=app:app scripts ./scripts
COPY --chown=app:app models/registry.json ./models/registry.json
COPY --chown=app:app processed/manifest.json processed/booster.txt processed/calibration.json processed/feature_spec.json processed/training_profile.json processed/portfolio_sample.csv processed/validation_bins.csv processed/serving_config.json ./processed/
COPY --chown=app:app reports ./reports
COPY --chown=app:app streamlit_app.py ./
COPY --chown=app:app ui ./ui
COPY --chown=app:app assets ./assets
COPY --chown=app:app static ./static
COPY --chown=app:app .streamlit ./.streamlit
RUN mkdir -p runtime && chown app:app runtime
USER app
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "loanguard.api:app", "--host", "0.0.0.0", "--port", "8000"]
