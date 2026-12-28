@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PY=%USERPROFILE%\anaconda3\python.exe"
if not exist "%PY%" set "PY=python.exe"
"%PY%" -B app.py --start
if errorlevel 1 pause
