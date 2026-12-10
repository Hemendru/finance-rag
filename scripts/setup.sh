#!/usr/bin/env bash
# One-time setup (macOS / Linux / WSL / Git-Bash). Needs: Python 3.10+, Node 18+, Docker.
set -e
cd "$(dirname "$0")/.."
docker compose up -d                                   # Qdrant + PostgreSQL
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
[ -f .env ] || cp .env.example .env
cd ../frontend && npm install
echo; echo "Setup done. Edit backend/.env (add your LLM key), then run scripts/dev.sh"
