[CmdletBinding()]
param(
    [string]$Destination,
    [string]$Python = '3.12',
    [switch]$Speaker
)

$ErrorActionPreference = 'Stop'
$studioRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
if (-not $Destination) { $Destination = Join-Path $studioRoot 'portable' }
$destinationPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'Install the standalone uv executable before building the portable folder.'
}
if (Test-Path -LiteralPath $destinationPath) {
    throw 'Choose a new destination folder.'
}

$portableParent = Split-Path -Parent $destinationPath
[IO.Directory]::CreateDirectory($portableParent) | Out-Null
$staging = Join-Path $portableParent ('.studio-portable-' + [guid]::NewGuid().ToString('N'))
[IO.Directory]::CreateDirectory($staging) | Out-Null
$pythonRoot = Join-Path $staging 'python'

uv python install $Python --install-dir $pythonRoot --no-bin --no-cache
if ($LASTEXITCODE -ne 0) { throw "Portable Python installation failed. Staging: $staging" }
$runtime = Get-ChildItem -LiteralPath $pythonRoot -Directory -Filter 'cpython-*' |
    Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'python.exe') } |
    Select-Object -First 1
if (-not $runtime) { throw "Portable Python interpreter not found. Staging: $staging" }
$interpreter = Join-Path $runtime.FullName 'python.exe'
$extras = if ($Speaker) { 'gui,cpu,download,speaker' } else { 'gui,cpu,download' }
$packages = Join-Path $staging 'packages'
uv pip install --python $interpreter --target $packages --no-cache "$studioRoot[$extras]"
if ($LASTEXITCODE -ne 0) { throw "Portable package installation failed. Staging: $staging" }

$launcher = @'
@echo off
setlocal
set "RVCSTUDIO_PORTABLE_HOME=%~dp0data"
set "RVCSTUDIO_MODEL_CACHE=%~dp0data\models"
set "PYTHONPATH=%~dp0packages"
set "PYTHONNOUSERSITE=1"
for /D %%P in ("%~dp0python\cpython-*") do (
    if exist "%%~fP\pythonw.exe" (
        start "" "%%~fP\pythonw.exe" -c "from rvcstudio.gui.main import main; raise SystemExit(main())" %*
        exit /b 0
    )
)
echo Portable Python interpreter not found.
exit /b 1
'@
Set-Content -LiteralPath (Join-Path $staging 'Start-Studio.bat') -Value $launcher -Encoding ascii
foreach ($name in @('LICENSE', 'THIRD_PARTY_NOTICES.md', 'README.md', 'README.ja.md')) {
    Copy-Item -LiteralPath (Join-Path $studioRoot $name) -Destination $staging
}
Move-Item -LiteralPath $staging -Destination $destinationPath
Write-Host "Portable Studio: $destinationPath"
