param([string]$script='evaluate.py',[string]$option='')
$env:PYTHONUTF8='1'; $env:PYTHONDONTWRITEBYTECODE='1'
if (!$env:CAM3576_ROOT) {$env:CAM3576_ROOT="$HOME\Desktop\project\Fish-Detection-Tracking-and-Classification-master"}
Push-Location $env:CAM3576_ROOT
try {
 $py='.venv\Scripts\python.exe';$db='tools/project_db.py'
 & $py $db status | Out-Null; if($LASTEXITCODE){exit 1}
 & $py $db preflight --step STEP-03 --command "Aurora V15 $script $option";if($LASTEXITCODE){exit 1}
 $params=@('-B',"$PSScriptRoot\$script"); if ($option){$params+=$option}
 & $py $db run --step STEP-03 --purpose "Aurora V15 $script $option" -- $py @params
 $res=$LASTEXITCODE
 & $py $db verify --step STEP-03; if($LASTEXITCODE){exit 1};exit $res
} finally {Pop-Location}
