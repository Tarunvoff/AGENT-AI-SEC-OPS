@echo off
REM ============================================================================
REM AISecOps Enterprise Backend - Start Script  
REM ============================================================================

echo.
echo ========================================================================
echo   AISecOps Enterprise Backend Server
echo ========================================================================
echo.
echo Starting server...
echo.

cd /d "%~dp0"
python -m uvicorn backend.enterprise_api:app --reload --port 8000 --host 0.0.0.0

pause
