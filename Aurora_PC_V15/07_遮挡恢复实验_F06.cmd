@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
if not defined CAM3576_ROOT set "CAM3576_ROOT=%USERPROFILE%\Desktop\project\Fish-Detection-Tracking-and-Classification-master"
pushd "%CAM3576_ROOT%" || goto error
set "PY=.venv\Scripts\python.exe"
set "DB=tools\project_db.py"
"%PY%" "%DB%" status >nul || goto error
"%PY%" "%DB%" preflight --step STEP-03 --command "Aurora F06 v15_5f_06.py" || goto error
"%PY%" "%DB%" run --step STEP-03 --purpose "Aurora F06 v15_5f_06.py" -- "%PY%" -B "%~dp0v15_5f_06.py" || goto error
"%PY%" "%DB%" verify --step STEP-03 || goto error
popd
exit /b 0
:error
echo Aurora F06 startup or check failed. See above.
pause
exit /b 1

