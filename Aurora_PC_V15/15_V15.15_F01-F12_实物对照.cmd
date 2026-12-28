@echo off
setlocal
cd /d "%~dp0" || exit /b 1
title Aurora V15.15-F.1 --live
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" -script "v15_15_console.py" -option "--live"
if errorlevel 1 pause
