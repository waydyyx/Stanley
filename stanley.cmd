@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Environnement manquant. Lance d'abord scripts\setup.cmd
  exit /b 1
)
:stanley_loop
".venv\Scripts\python.exe" -m stanley %*
set "EXITCODE=%ERRORLEVEL%"
if "%EXITCODE%"=="42" (
  echo [Stanley] Redemarrage en cours...
  timeout /t 1 /nobreak >nul
  goto stanley_loop
)
if "%EXITCODE%"=="10" exit /b 10
if not "%EXITCODE%"=="0" (
  if exist "data\self_improve\pending_boot.json" (
    echo [Stanley] Crash au demarrage apres auto-modification. Rollback automatique...
    ".venv\Scripts\python.exe" scripts\watchdog_rollback.py
    if not errorlevel 1 goto stanley_loop
  )
)
exit /b %EXITCODE%
