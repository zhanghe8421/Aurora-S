@echo off
setlocal
cd /d "%~dp0" || exit /b 1
title Aurora V15.9-D.1 --live
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" -script "v15_9_video_console.py" -option "--live"
if errorlevel 1 pause
