@echo off
cd /d %~dp0..
start "backend" cmd /k "cd backend && call .venv\Scripts\activate.bat && python -m uvicorn app.main:app --reload --port 8001"
start "frontend" cmd /k "cd frontend && npm.cmd run dev"
