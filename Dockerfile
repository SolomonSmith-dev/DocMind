FROM python:3.11.18-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libmagic1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
COPY src/ src/
COPY field/ field/

# --index-url, never --extra-index-url: pip then takes the CPU-only torch wheel
# and not the multi-GB CUDA wheels. Core dependencies only, no extras.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir .

# The field deploy runs the api as this user ("user: docmind" in
# docker-compose.field.yml). No USER line here: the default compose file
# writes uploads to a host folder as root, as on main.
RUN useradd --create-home --uid 1000 docmind \
    && mkdir -p data/uploads \
    && chown docmind data/uploads

# The embedding model is stored at build time, so the server makes no
# Hugging Face request at run time.
ENV HF_HOME=/app/.cache/huggingface
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')" \
    && chown -R docmind .cache
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

EXPOSE 8000

CMD ["uvicorn", "docmind.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
