@echo off
title Class 8 AI Tutor - FastAPI Backend
echo ===================================================
echo   Starting Class 8 Agentic AI Tutor Backend...
echo ===================================================

:: 1. Switch to the exact directory where this .bat file is located
cd /d "%~dp0"

:: 2. Activate Python virtual environment
if exist "venv\Scripts\activate.bat" (
    call "venv\Scripts\activate.bat"
    echo [OK] Virtual environment activated.
) else (
    echo [ERROR] Virtual environment 'venv' not found!
    echo Please run: python -m venv venv ^&^& .\venv\Scripts\activate ^&^& pip install -r requirements.txt
    pause
    exit /b 1
)

:: 3. Start FastAPI server (watching only backend folder so file uploads do not reload server)
echo [OK] Starting FastAPI server on http://127.0.0.1:8000 ...
echo [TIP] Open frontend\index.html in your browser to use the app.
echo.
uvicorn backend.main:app --reload --reload-dir backend

pause
