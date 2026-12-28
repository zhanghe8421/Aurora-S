@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
if not defined CAM3576_ROOT set "CAM3576_ROOT=%USERPROFILE%\Desktop\project\Fish-Detection-Tracking-and-Classification-master"
pushd "%CAM3576_ROOT%" || goto error
set "PY=.venv\Scripts\python.exe"
set "DB=tools\project_db.py"
"%PY%" "%DB%" status >nul || goto error
"%PY%" "%DB%" preflight --step STEP-03 --command "Aurora V15.5-E --replay B02" || goto error
"%PY%" "%DB%" run --step STEP-03 --purpose "Aurora V15.5-E --replay B02" -- "%PY%" -B "%~dp0v15_5e_console.py" --replay B02 || goto error
"%PY%" "%DB%" verify --step STEP-03 || goto error
popd
exit /b 0
:error
echo Aurora V15.5-E startup or check failed. See above.
pause
exit /b 1

