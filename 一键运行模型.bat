@echo off
chcp 65001 >nul
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_model.ps1"
if errorlevel 1 (
  echo.
  echo Execution failed. Review the error above.
  pause
  exit /b 1
)
pause
