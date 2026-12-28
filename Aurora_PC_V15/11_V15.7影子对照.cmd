@echo off
setlocal
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
if not defined CAM3576_ROOT set CAM3576_ROOT=%USERPROFILE%\Desktop\project\Fish-Detection-Tracking-and-Classification-master
pushd "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File run.ps1 -script "v15_7_shadow_console.py"
set code=%errorlevel%
popd
exit /b %code%
