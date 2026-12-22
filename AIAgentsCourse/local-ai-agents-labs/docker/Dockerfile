# Lab services (mock Elasticsearch, bank APIs, LLM gateway) in one container.
FROM python:3.12-slim
WORKDIR /labs
COPY requirements.txt .
RUN pip install --no-cache-dir fastapi==0.168.0 uvicorn==0.54.0 httpx==0.29.0 pydantic==2.13.5 numpy==2.5.3 PyYAML==6.0.3
COPY mockstack mockstack
COPY data/generate_data.py data/generate_data.py
COPY data/gen data/gen
COPY scripts/start_services.py scripts/start_services.py
COPY config config
RUN python data/generate_data.py
ENV LAB_BIND_HOST=0.0.0.0 OLLAMA_URL=http://ollama:11434
EXPOSE 9200 8100 4000
CMD ["python", "scripts/start_services.py", "--foreground"]
