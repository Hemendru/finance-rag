@echo off
REM One-time setup for Windows
cd /d %~dp0..
cd backend
if exist "C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python312\python.exe" (
  "C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python312\python.exe" -m venv .venv
) else (
  python -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
if not exist .env copy .env.example .env
cd ..\frontend
npm.cmd install
echo.
echo Setup done. Then run scripts\dev.bat
