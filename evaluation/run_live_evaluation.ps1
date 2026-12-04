param(
    [string]$DocumentId = "d17299b0-44a2-432f-85cb-806d0c2bdb96",
    [int]$TopK = 8
)

$ErrorActionPreference = "Stop"
Set-Location "C:\Users\lalit\Documents\Junk\prtotype-cloude"

$dockerExe = "C:\Program Files\Docker\Docker\Docker Desktop.exe"
$dockerProcess = Get-Process -Name "Docker Desktop" -ErrorAction SilentlyContinue
if (-not $dockerProcess) {
    Start-Process -FilePath $dockerExe
}

$ready = $false
for ($i = 0; $i -lt 40; $i++) {
    docker info *> $null
    if ($LASTEXITCODE -eq 0) {
        $ready = $true
        break
    }
    Start-Sleep -Seconds 5
}
if (-not $ready) {
    docker desktop restart *> $null
    for ($i = 0; $i -lt 60; $i++) {
        docker info *> $null
        if ($LASTEXITCODE -eq 0) {
            $ready = $true
            break
        }
        Start-Sleep -Seconds 5
    }
}
if (-not $ready) {
    throw "Docker engine did not become ready"
}

$runDir = Join-Path "C:\Users\lalit\Documents\Junk\prtotype-cloude\evaluation" (
    "run-live-" + (Get-Date -Format "yyyyMMdd-HHmmss")
)
New-Item -ItemType Directory -Path $runDir -Force | Out-Null

docker compose up -d mongodb admin
if ($LASTEXITCODE -ne 0) {
    throw "Failed to start MongoDB and backend services"
}

docker compose cp "evaluation\run_evaluation.py" "admin:/tmp/run_evaluation.py"
docker compose cp "evaluation\test_dataset.csv" "admin:/tmp/test_dataset.csv"
docker compose exec -T -w /app admin env PYTHONPATH=/app python /tmp/run_evaluation.py `
    --dataset /tmp/test_dataset.csv `
    --document-id $DocumentId `
    --top-k $TopK `
    --output-dir /tmp/rag-evaluation-current
if ($LASTEXITCODE -ne 0) {
    throw "Live RAG evaluation failed"
}

docker compose cp "admin:/tmp/rag-evaluation-current/result_recording.csv" (Join-Path $runDir "evaluation_results.csv")
docker compose cp "admin:/tmp/rag-evaluation-current/detailed_results.json" (Join-Path $runDir "detailed_results.json")
docker compose cp "admin:/tmp/rag-evaluation-current/evaluation_summary.md" (Join-Path $runDir "evaluation_summary.md")

& ".\admin\.venv\Scripts\python.exe" "evaluation\report_generator.py" `
    --details (Join-Path $runDir "detailed_results.json") `
    --output-dir $runDir
if ($LASTEXITCODE -ne 0) {
    throw "Report generation failed"
}

Write-Output "Evaluation output: $runDir"
