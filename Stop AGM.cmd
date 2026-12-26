@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
title Stop AGM
set "AGM_PYTHON=python"
if exist ".venv\Scripts\python.exe" set "AGM_PYTHON=.venv\Scripts\python.exe"
"%AGM_PYTHON%" -m r2.launch --stop %*
if errorlevel 1 pause
