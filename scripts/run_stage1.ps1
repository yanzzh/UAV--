param(
    [ValidateSet('check', 'smoke', 'test', 'train')]
    [string]$Mode = 'check',
    [string]$PythonPath = 'E:\software\anaconda\anaconda_envs\learn_pytorch\python.exe'
)

$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $PythonPath)) {
    throw "Python not found: $PythonPath. Pass -PythonPath to select an interpreter."
}
$projectDir = Split-Path -Parent $PSScriptRoot
$entryPoint = switch ($Mode) {
    'check' { 'check_stage1_environment.py' }
    'smoke' { 'smoke_stage1.py' }
    'train' { 'train_gnn_router.py' }
}
Push-Location $projectDir
try {
    if ($Mode -eq 'test') {
        & $PythonPath -m unittest discover -s tests -v
    } else {
        & $PythonPath $entryPoint
    }
    $resultCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $resultCode
