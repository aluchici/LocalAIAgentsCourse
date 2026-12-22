# CPU-only lab image. Build args let you point pip at the bank's internal mirror.
FROM python:3.12-slim

ARG PIP_INDEX_URL=https://pypi.org/simple
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ENV PIP_INDEX_URL=${PIP_INDEX_URL} \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends git iputils-ping curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/ops-course
COPY requirements.txt .
RUN pip install -r requirements.txt --extra-index-url ${TORCH_INDEX_URL}

COPY . .
RUN pip install -e . \
    && python scripts/generate_data.py \
    && python scripts/make_certs.py \
    && (test -f .env || cp .env.example .env)

# Optional: bake the embedding model in (needs the HF mirror at build time)
# RUN HF_ENDPOINT=https://hf-mirror.example.internal python scripts/cache_embedding_model.py

EXPOSE 8000 8443 8888
# Jupyter keeps its access token (printed in the log); bind to localhost unless behind JupyterHub/VDI.
CMD ["bash", "-lc", "python scripts/start_services.py & jupyter lab --ip 127.0.0.1 --no-browser"]
