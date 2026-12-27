param(
    [switch]$Headless,
    [switch]$Diagnostics,
    [int]$Port = 17845,
    [string]$DataDir = "I:\Development\GazeWard\data",
    [string]$ModelDir = "I:\Development\GazeWard\data\models",
    [string]$DllDir = "I:\Development\GazeWard\data\runtime\directml",
    [switch]$Rebuild
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$ExePath = Join-Path $RepoRoot "data\bin\gazeward-daemon.exe"
$ActivateScript = Join-Path $RepoRoot "data\toolchains\activate.ps1"

if ($Rebuild -or -not (Test-Path $ExePath)) {
    if (-not (Test-Path $ActivateScript)) {
        throw "Portable toolchain activate script not found: $ActivateScript"
    }
    . $ActivateScript
    New-Item -ItemType Directory -Force -Path (Split-Path $ExePath -Parent) | Out-Null
    Push-Location $RepoRoot
    try {
        blood build gazeward_desktop.main --release -o $ExePath
        if ($LASTEXITCODE -ne 0) {
            throw "blood build failed with exit code $LASTEXITCODE"
        }
    }
    finally {
        Pop-Location
    }
}

$argsList = @(
    "--port", "$Port",
    "--data-dir", $DataDir,
    "--model-dir", $ModelDir,
    "--dll-dir", $DllDir
)
if ($Headless) {
    $argsList += "--headless"
} else {
    $argsList += "--ui"
    if ($Diagnostics) {
        $argsList += "--diagnostics"
    }
}

Write-Host "GazeWard launcher:"
Write-Host "  Binary:    $ExePath"
Write-Host "  Token:     $(Join-Path $DataDir 'token')"
Write-Host "  Extension: $(Join-Path $RepoRoot 'extension\dist')"
Write-Host "  Endpoint:  ws://127.0.0.1:$Port/ws"

& $ExePath @argsList
