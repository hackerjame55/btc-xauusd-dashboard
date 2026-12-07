@echo off
chcp 65001 >nul
title BTC ^& XAUUSD Market Intelligence Dashboard
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not found in PATH. Please install Python 3.12+ first.
    pause
    exit /b 1
)

echo ================================================================
echo   Starting BTC ^& XAUUSD Market Intelligence Dashboard...
echo   Browser will open automatically at http://127.0.0.1:8000
echo   Press Ctrl+C to stop the server.
echo ================================================================
echo.

start "" /b cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"
python run.py

echo.
echo Server stopped.
pause
