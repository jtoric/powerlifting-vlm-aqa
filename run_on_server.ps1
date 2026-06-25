<#
.SYNOPSIS
    Deploy the benchmark to a remote GPU server, run it via Apptainer, fetch results.

.DESCRIPTION
    Windows/PowerShell version using Apptainer instead of Docker (no root required
    on the server). Uses scp (ships with Windows OpenSSH; no rsync needed).

    1. Copies the project files (code + data) to the server.
    2. Runs server_run.sh on the server (pulls Apptainer images on first run,
       starts Ollama, runs benchmark.py).
    3. Copies benchmark_results/ back to this machine.

    Server prereqs: Apptainer installed, NVIDIA driver (for GPU).

.PARAMETER Remote
    SSH target, e.g. user@host.

.PARAMETER RemoteDir
    Directory on the server to deploy into. Defaults to ~/mipropaper.

.EXAMPLE
    .\run_on_server.ps1 korisnik@server.example.com
    .\run_on_server.ps1 korisnik@gpu-box -RemoteDir /home/korisnik/mipropaper
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$Remote,

    [string]$RemoteDir = "~/mipropaper"
)

$ErrorActionPreference = "Stop"

# Files/dirs to send — explicitly listed to skip .venv, benchmark_results, .git, etc.
$items = @(
    "analyze_lift.py",
    "benchmark.py",
    "requirements.txt",
    "server_run.sh",
    "data"
)

Write-Host ">> Creating remote dir $RemoteDir ..."
ssh $Remote "mkdir -p $RemoteDir"

Write-Host ">> Copying project to ${Remote}:$RemoteDir ..."
scp -r $items "${Remote}:$RemoteDir/"

Write-Host ">> Running benchmark on server via Apptainer (first run pulls images + models)..."
ssh $Remote "bash $RemoteDir/server_run.sh $RemoteDir"

Write-Host ">> Fetching results back to .\benchmark_results ..."
New-Item -ItemType Directory -Force -Path "benchmark_results" | Out-Null
scp -r "${Remote}:$RemoteDir/benchmark_results/*" "benchmark_results/"

Write-Host ">> Done. Results in .\benchmark_results\ (see summary.csv)."
