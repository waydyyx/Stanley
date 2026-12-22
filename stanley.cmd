@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Environnement manquant. Lance d'abord scripts\setup.cmd
  exit /b 1
)
".venv\Scripts\python.exe" -m stanley %*
