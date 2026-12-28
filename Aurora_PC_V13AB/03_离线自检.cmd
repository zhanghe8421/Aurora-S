@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PY=%USERPROFILE%\anaconda3\python.exe"
if not exist "%PY%" set "PY=python.exe"
"%PY%" -B selftest.py
if not defined AURORA_CI pause
