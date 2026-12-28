@echo off
setlocal
cd /d "%~dp0" || exit /b 1
title Aurora V15.15-F.1 --sim
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" -script "v15_15_console.py" -option "--sim"
if errorlevel 1 pause
