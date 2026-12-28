@echo off
setlocal
cd /d "%~dp0" || exit /b 1
title Aurora V15.8-D.1 --live
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" -script "v15_8_console.py" -option "--live"
if errorlevel 1 (
 echo V15.8 startup or verification failed. See the log above.
 pause
 exit /b 1
)
exit /b 0
