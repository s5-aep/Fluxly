@echo off
setlocal
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (
    echo Please install uv from https://docs.astral.sh/uv/ and reopen this file.
    pause
    exit /b 1
)
echo Starting Fluxly. First launch may take a few minutes...
uv run --locked main.py
if errorlevel 1 (
    pause
    exit /b 1
)
