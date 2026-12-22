#!/usr/bin/env bash
# Thin wrapper - all options:  ./scripts/download_models.sh --help
cd "$(dirname "$0")/.." && exec python scripts/download_models.py "$@"
