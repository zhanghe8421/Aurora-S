@echo off
setlocal
cd /d "%~dp0" || exit /b 1
title Aurora V15.17 offline 
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" -script "v15_17/demo.py"
if errorlevel 1 pause
