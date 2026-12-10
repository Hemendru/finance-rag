#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."
cd backend

if [ ! -d .venv-wsl ]; then
  python3 -m venv .venv-wsl
fi

source .venv-wsl/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

[ -f .env ] || cp .env.example .env
mkdir -p data

export DATABASE_URL="sqlite:///./data/app.db"
export QDRANT_URL=""
export QDRANT_PATH="./data/qdrant"
export DATA_DIR="./data"

python -m uvicorn app.main:app --host 0.0.0.0 --port 8001
