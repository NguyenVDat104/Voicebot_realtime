@echo off
setlocal
cd /d "%~dp0" || exit /b 1
docker info >nul 2>&1
if errorlevel 1 (
  echo Start Docker Desktop and retry.
  pause
  exit /b 1
)
if not exist ".env" (
  echo Configure .env from .env.example first.
  pause
  exit /b 1
)
docker compose config --quiet || exit /b 1
docker compose up -d --build --wait --wait-timeout 600
if errorlevel 1 (
  echo Check the port, model cache and docker compose logs voicebot.
  pause
  exit /b 1
)
echo Voicebot is ready on http://127.0.0.1:8000/
start "" "http://127.0.0.1:8000/"
