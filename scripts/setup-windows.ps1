[CmdletBinding()]
param(
    [ValidateSet('CPU', 'DirectML', 'ROCm', 'CUDA', 'CUDA-Legacy')]
    [string]$Backend = 'DirectML',
    [string]$Python = '3.12',
    [ValidatePattern('^gfx[0-9a-f]+$')]
    [string]$RocmDevice,
    [string]$RocmTorchVersion = '2.15.0+rocm10.3.0a20261124',
    [switch]$Speaker,
    [switch]$SkipStudio
)

$ErrorActionPreference = 'Stop'
$studioRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$runtimeRoot = Join-Path $studioRoot 'runtimes'
$runtimeName = $Backend.ToLowerInvariant()

function Invoke-Step {
    param([scriptblock]$Step)
    & $Step
    if ($LASTEXITCODE -ne 0) {
        throw "Setup command exited with code $LASTEXITCODE"
    }
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'Install the standalone uv executable before running setup. https://docs.astral.sh/uv/getting-started/installation/'
}
if ($Backend -eq 'ROCm' -and -not $RocmDevice) {
    throw 'Pass -RocmDevice for the GPU target listed in the TheRock compatibility table.'
}

if (-not $SkipStudio) {
    $studio = Join-Path $runtimeRoot 'studio'
    if (-not (Test-Path -LiteralPath (Join-Path $studio 'Scripts/python.exe'))) {
        Invoke-Step { uv venv --python $Python --no-project $studio }
    }
    $studioPython = Join-Path $studio 'Scripts/python.exe'
    $extras = if ($Speaker) { 'gui,cpu,download,speaker' } else { 'gui,cpu,download' }
    Invoke-Step { uv pip install --python $studioPython --no-cache --upgrade "$studioRoot[$extras]" }
}
if ($Backend -eq 'CPU') {
    if ($SkipStudio) { throw 'CPU is supplied by the Studio environment. Remove -SkipStudio.' }
    return
}

$worker = Join-Path $runtimeRoot $runtimeName
if (-not (Test-Path -LiteralPath (Join-Path $worker 'Scripts/python.exe'))) {
    Invoke-Step { uv venv --python $Python --no-project $worker }
}
$workerPython = Join-Path $worker 'Scripts/python.exe'
if ($Backend -eq 'DirectML') {
    Invoke-Step { uv pip install --python $workerPython --no-cache "$studioRoot[directml]" }
} elseif ($Backend -eq 'ROCm') {
    Invoke-Step { & $PSScriptRoot/install-torch-runtime.ps1 -Python $workerPython -RocmDevice $RocmDevice -RocmTorchVersion $RocmTorchVersion }
} elseif ($Backend -eq 'CUDA-Legacy') {
    Invoke-Step { & $PSScriptRoot/install-torch-runtime.ps1 -Python $workerPython -Legacy }
} else {
    Invoke-Step { & $PSScriptRoot/install-torch-runtime.ps1 -Python $workerPython }
}

$env:PYTHONPATH = Join-Path $studioRoot 'src'
Invoke-Step { & $workerPython -m rvcstudio.worker $runtimeName probe }
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue) -and -not $env:RVCSTUDIO_FFMPEG) {
    Write-Warning 'Install FFmpeg on PATH or set RVCSTUDIO_FFMPEG before importing audio.'
}
