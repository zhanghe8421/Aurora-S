@echo off
setlocal
cd /d "%~dp0" || exit /b 1
title Aurora V15.12-E.1 UI2 --live
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" -script "v15_12_record.py" -option "--live"
if errorlevel 1 pause
