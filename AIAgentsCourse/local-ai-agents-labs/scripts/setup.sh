#!/usr/bin/env bash
# One-time setup on Linux / WSL2 / macOS.   WITH_GPU_EXTRAS=1 ./scripts/setup.sh   to add torch/unsloth extras.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
$PY -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11+ required"'
[ -d .venv ] || $PY -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
if [ "${WITH_GPU_EXTRAS:-0}" = "1" ]; then
  echo ">> install torch for your CUDA first if needed: pip install torch --index-url https://download.pytorch.org/whl/cu124"
  pip install -r requirements-finetune.txt
fi
python data/generate_data.py
command -v ollama >/dev/null || echo "!! Ollama not found: curl -fsSL https://ollama.com/install.sh | sh   (or your internal package)"
cat <<'MSG'

Setup done. Next:
  source .venv/bin/activate
  ollama serve                              # if not already running as a service
  python scripts/download_models.py         # models for your GPU profile (re-runnable)
  python scripts/start_services.py          # mock Elasticsearch, bank APIs, LLM gateway
  jupyter lab labs/                         # start with 00_environment_check.ipynb
MSG
