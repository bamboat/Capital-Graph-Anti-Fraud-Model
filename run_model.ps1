param(
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    throw "Python environment not found. Run install_env.ps1 first."
}

if (-not $OutputDir) {
    $Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $OutputDir = Join-Path $ProjectRoot "outputs\run_$Timestamp"
}

& $Python (Join-Path $ProjectRoot "src\fraud_graph_pipeline.py") `
    --accounts (Join-Path $ProjectRoot "data\accounts.xlsx") `
    --edges (Join-Path $ProjectRoot "data\transactions.xlsx") `
    --labels (Join-Path $ProjectRoot "data\labels.xlsx") `
    --output-dir $OutputDir `
    --top-n-accounts 30 `
    --top-k-paths 5

if ($LASTEXITCODE -ne 0) {
    throw "Model execution failed with exit code $LASTEXITCODE."
}

& $Python (Join-Path $ProjectRoot "scripts\generate_competition_deliverables.py") `
    --data-dir (Join-Path $ProjectRoot "data") `
    --output-dir $OutputDir

if ($LASTEXITCODE -ne 0) {
    throw "Competition deliverable generation failed with exit code $LASTEXITCODE."
}

$TemporalDir = Join-Path $OutputDir "temporal_validation"
& $Python (Join-Path $ProjectRoot "scripts\run_time_split_validation.py") `
    --accounts (Join-Path $ProjectRoot "data\accounts.xlsx") `
    --edges (Join-Path $ProjectRoot "data\transactions.xlsx") `
    --labels (Join-Path $ProjectRoot "data\labels.xlsx") `
    --output-dir $TemporalDir

if ($LASTEXITCODE -ne 0) {
    throw "Temporal validation failed with exit code $LASTEXITCODE."
}

Copy-Item -LiteralPath (Join-Path $TemporalDir "time_split_metrics.json") `
    -Destination (Join-Path $OutputDir "temporal_split_metrics.json") -Force

Write-Host ""
Write-Host "Model completed. Output directory: $OutputDir" -ForegroundColor Green
