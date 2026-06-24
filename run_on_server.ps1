<#
.SYNOPSIS
    Deploy the benchmark to a remote GPU server, run it in Docker, fetch results.

.DESCRIPTION
    Windows/PowerShell version of run_on_server.sh (uses scp, which ships with
    Windows OpenSSH; no rsync required).

    1. Copies the project files (code + data) to the server.
    2. Builds + runs docker compose there (ollama + benchmark, GPU-accelerated).
    3. Copies benchmark_results/ back to this machine.

    Server prereqs: Docker + NVIDIA driver + NVIDIA Container Toolkit.

.PARAMETER Remote
    SSH target, e.g. user@host.

.PARAMETER RemoteDir
    Directory on the server to deploy into. Defaults to ~/mipropaper.

.EXAMPLE
    .\run_on_server.ps1 ubuntu@1.2.3.4
    .\run_on_server.ps1 ubuntu@gpu-box -RemoteDir /home/ubuntu/mipropaper
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$Remote,

    [string]$RemoteDir = "~/mipropaper"
)

$ErrorActionPreference = "Stop"

# Files/dirs to send. We list them explicitly so we never copy .venv, results,
# .git, etc. (scp has no rsync-style excludes).
$items = @(
    "analyze_lift.py",
    "benchmark.py",
    "requirements.txt",
    "Dockerfile",
    "docker-compose.yml",
    ".dockerignore",
    "data"
)

Write-Host ">> Creating remote dir $RemoteDir ..."
ssh $Remote "mkdir -p $RemoteDir"

Write-Host ">> Copying project to ${Remote}:$RemoteDir ..."
# -r so the data/ directory is copied recursively.
scp -r $items "${Remote}:$RemoteDir/"

Write-Host ">> Building and running benchmark on the server (this can take a while)..."
ssh $Remote "cd $RemoteDir && docker compose run --rm --build benchmark"

Write-Host ">> Fetching results back to .\benchmark_results ..."
New-Item -ItemType Directory -Force -Path "benchmark_results" | Out-Null
scp -r "${Remote}:$RemoteDir/benchmark_results/*" "benchmark_results/"

Write-Host ">> Done. Results in .\benchmark_results\ (see summary.csv)."
