<#
.SYNOPSIS
    One-click offline launcher for TARB Song DNA (127.0.0.1:8765).
.DESCRIPTION
    Starts the local TARB dashboard server (v1 + v2 + v3 MERT) and opens the
    browser automatically once ready. Uses the full FMA catalog when ../data
    is available, and falls back automatically to the bundled demo_data/ pack
    so a fresh clone runs immediately without downloading the 8 GB dataset.
#>

param(
    [string]$DataDir = "",
    [int]$Port = 8765,
    [switch]$Demo
)

$ErrorActionPreference = "Stop"

$TarbDir = Split-Path -Parent $PSScriptRoot
$WorkspaceRoot = Split-Path -Parent $TarbDir
$HostAddr = "127.0.0.1"
$BaseUrl = "http://${HostAddr}:${Port}/"
$HealthUrl = "http://${HostAddr}:${Port}/api/catalog?limit=1"

try {
    $Host.UI.RawUI.WindowTitle = "Tarb Song DNA - Offline Server (${HostAddr}:${Port})"
} catch {}

function Test-TarbRunning {
    try {
        $resp = Invoke-WebRequest -Uri $HealthUrl -UseBasicParsing -TimeoutSec 2
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

if (Test-TarbRunning) {
    Write-Host "[Tarb] Already running at $BaseUrl - opening browser..." -ForegroundColor Green
    Start-Process $BaseUrl
    exit 0
}

# Resolve Python interpreter (prefer local .venv, then PATH)
$VenvPython = Join-Path $TarbDir ".venv\Scripts\python.exe"
if (Test-Path $VenvPython) {
    $PythonExe = $VenvPython
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $PythonExe = "python"
} else {
    Write-Host "[Tarb] Python 3.11+ was not found on PATH." -ForegroundColor Red
    Write-Host "Install Python 3.11+ and run: pip install -e ." -ForegroundColor Yellow
    Read-Host "Press Enter to close"
    exit 1
}

# Resolve data root: explicit flag -> TARB_DATA_DIR -> full ../data -> bundled demo_data
$FullDataDir = Join-Path $WorkspaceRoot "data"
$DemoDataDir = Join-Path $TarbDir "demo_data"
$ModeLabel = "Full Catalog"

if ($Demo) {
    $ResolvedDataDir = $DemoDataDir
    $ModeLabel = "Bundled Demo (16 tracks, 8 genres)"
} elseif ($DataDir) {
    $ResolvedDataDir = $DataDir
} elseif ($env:TARB_DATA_DIR) {
    $ResolvedDataDir = $env:TARB_DATA_DIR
} elseif ((Test-Path (Join-Path $FullDataDir "catalog\catalog_manifest.json")) -and (Test-Path (Join-Path $FullDataDir "fma\fma_small"))) {
    $ResolvedDataDir = $FullDataDir
} elseif (Test-Path (Join-Path $DemoDataDir "catalog\catalog_manifest.json")) {
    $ResolvedDataDir = $DemoDataDir
    $ModeLabel = "Bundled Demo (16 tracks, 8 genres)"
} else {
    Write-Host "[Tarb] Could not find catalog data in ../data or ./demo_data." -ForegroundColor Red
    Write-Host "See README.md for setup instructions." -ForegroundColor Yellow
    Read-Host "Press Enter to close"
    exit 1
}

$ManifestPath = Join-Path $ResolvedDataDir "catalog\catalog_manifest.json"
$FeaturesPath = Join-Path $ResolvedDataDir "catalog\catalog_features.csv"
$ScalerPath = Join-Path $ResolvedDataDir "eval_m2\eval_scaler_dev.json"
$EvalPath = Join-Path $ResolvedDataDir "eval_m2\eval_results.json"
$LyricsCacheDir = Join-Path $ResolvedDataDir "lyrics_cache"

$AudioDir = Join-Path $ResolvedDataDir "fma\fma_small"
if (-not (Test-Path $AudioDir)) {
    $AudioDir = Join-Path $ResolvedDataDir "audio"
}

foreach ($reqPath in @($ManifestPath, $FeaturesPath, $ScalerPath, $AudioDir)) {
    if (-not (Test-Path $reqPath)) {
        Write-Host "[Tarb] Missing required path: $reqPath" -ForegroundColor Red
        Read-Host "Press Enter to close"
        exit 1
    }
}

Write-Host ""
Write-Host "  TARB Song DNA - Starting 100% Offline Dashboard..." -ForegroundColor Green
Write-Host "  Mode : $ModeLabel" -ForegroundColor Cyan
Write-Host "  Data : $ResolvedDataDir" -ForegroundColor DarkGray
Write-Host "  URL  : $BaseUrl (Close this window or press Ctrl+C to stop)" -ForegroundColor DarkGray
Write-Host ""

# Open the browser automatically once the server responds on /api/catalog
$browserOpener = Start-Job -ScriptBlock {
    param($CheckUrl, $OpenUrl)
    for ($i = 0; $i -lt 75; $i++) {
        try {
            $r = Invoke-WebRequest -Uri $CheckUrl -UseBasicParsing -TimeoutSec 1
            if ($r.StatusCode -eq 200) {
                Start-Process $OpenUrl
                return
            }
        } catch {
            Start-Sleep -Milliseconds 400
        }
    }
} -ArgumentList $HealthUrl, $BaseUrl

Set-Location $TarbDir
$env:PYTHONPATH = $TarbDir
$env:TARB_DATA_DIR = $ResolvedDataDir

$argsList = @(
    "-m", "tarb", "serve",
    "--catalog-manifest", $ManifestPath,
    "--catalog-features-csv", $FeaturesPath,
    "--dev-scaler-json", $ScalerPath,
    "--audio-dir", $AudioDir,
    "--lyrics-cache-dir", $LyricsCacheDir,
    "--host", $HostAddr,
    "--port", "$Port"
)
if (Test-Path $EvalPath) {
    $argsList += @("--eval-results-json", $EvalPath)
}

try {
    & $PythonExe @argsList
    $exitCode = $LASTEXITCODE
} finally {
    if ($browserOpener) {
        Stop-Job $browserOpener -ErrorAction SilentlyContinue | Out-Null
        Remove-Job $browserOpener -Force -ErrorAction SilentlyContinue | Out-Null
    }
}

if ($exitCode -ne 0) {
    Write-Host ""
    Write-Host "[Tarb] Server exited with code $exitCode." -ForegroundColor Red
    Write-Host "If packages are missing, run: pip install -e ." -ForegroundColor Yellow
    Read-Host "Press Enter to close"
}
