@echo off
setlocal
set "PYTHONUTF8=1"
set "CAM3576_ROOT=%USERPROFILE%\Desktop\project\Fish-Detection-Tracking-and-Classification-master"
set "entry=%~dp0studio.py"
set "video=%~f1"
set "py=.venv\Scripts\python.exe"
set "db=tools\project_db.py"
cd /d "%CAM3576_ROOT%" || goto failed
if not exist "%py%" goto failed
"%py%" %db% status >nul || goto failed
"%py%" %db% preflight --step STEP-03 --command "PC V1.2 local interactive replay" || goto failed
if /i "%~1"=="--test" goto smoke
if not "%~1"=="" goto withfile
"%py%" %db% run --step STEP-03 --purpose "PC V1.2 interactive replay" -- "%py%" -B "%entry%"
goto finish
:withfile
"%py%" %db% run --step STEP-03 --purpose "PC V1.2 local file" -- "%py%" -B "%entry%" "%video%"
goto finish
:smoke
"%py%" %db% run --step STEP-03 --purpose "PC V1.2 four-view regression" -- "%py%" -B "%~dp0multi_check.py" || goto failed
"%py%" %db% run --step STEP-03 --purpose "PC V1.2 interactive regression via launcher" -- "%py%" -B "%~dp0ui_check.py"
:finish
set "res=%errorlevel%"
"%py%" %db% verify --step STEP-03 || goto failed
"%py%" %db% verify --all || goto failed
"%py%" %db% sync || goto failed
"%py%" %db% export || goto failed
if not "%res%"=="0" goto failed
exit /b 0
:failed
echo Start or check failed. Check the project path and messages above.
if /i not "%~1"=="--test" pause
exit /b 1
