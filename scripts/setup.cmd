@echo off
setlocal
cd /d "%~dp0\.."
where uv >nul 2>nul || python -m pip install uv
if not exist ".venv\Scripts\python.exe" uv venv --python 3.12 .venv
uv sync
".venv\Scripts\python.exe" scripts\telecharger_modeles.py hand
pushd ui
call npm.cmd install
if errorlevel 1 (popd & exit /b 1)
call npm.cmd run build
if errorlevel 1 (popd & exit /b 1)
popd
".venv\Scripts\python.exe" scripts\verifier_peripheriques.py
