$ErrorActionPreference = "Stop"

$env:HF_HOME = Join-Path $PSScriptRoot ".cache\huggingface"
$env:XDG_CACHE_HOME = Join-Path $PSScriptRoot ".cache"
$env:TORCH_HOME = Join-Path $PSScriptRoot ".cache\torch"

$pythonExe = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$mainPy = Join-Path $PSScriptRoot "main.py"

if ($args.Count -eq 0) {
    & $pythonExe $mainPy --mode http
} else {
    & $pythonExe $mainPy @args
}
