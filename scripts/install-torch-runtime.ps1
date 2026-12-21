[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string]$Python,
    [ValidatePattern('^gfx[0-9a-f]+$')]
    [string]$RocmDevice,
    [string]$RocmTorchVersion,
    [switch]$Legacy
)

$ErrorActionPreference = 'Stop'
$studioRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$runtimeExtras = $studioRoot
if ($RocmDevice) {
    uv pip install --python $Python --no-cache --extra-index-url https://nightly.repo.amd.com/rocm/whl-next/ "torch[device-$RocmDevice]==$RocmTorchVersion"
} elseif ($Legacy) {
    uv pip install --python $Python --no-cache --index-url https://download.pytorch.org/whl/cu118 'torch==2.7.1+cu118'
} else {
    uv pip install --python $Python --no-cache --index-url https://download.pytorch.org/whl/cu128 'torch==2.7.1+cu128'
    $runtimeExtras = "$studioRoot[cuda]"
}
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed' }
uv pip install --python $Python --no-cache $runtimeExtras 'bs-roformer==0.3.10' 'rotary-embedding-torch==0.9.2'
if ($LASTEXITCODE -ne 0) { throw 'Inference worker installation failed' }
