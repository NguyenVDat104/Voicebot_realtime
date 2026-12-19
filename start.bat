@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not defined VOICEBOT_PYTHON if exist ".venv\Scripts\python.exe" set "VOICEBOT_PYTHON=%CD%\.venv\Scripts\python.exe"
if not defined VOICEBOT_PYTHON set "VOICEBOT_PYTHON=python"
"%VOICEBOT_PYTHON%" -B -m audio_processing.voice_model
if errorlevel 1 echo Local voice unavailable. Starting with Edge-TTS only.
"%VOICEBOT_PYTHON%" -B launcher.py
if errorlevel 1 (
  echo Check VOICEBOT_PYTHON and run python -m pip install -r requirements.txt
  pause
  exit /b 1
)
