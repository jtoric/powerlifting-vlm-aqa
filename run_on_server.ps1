<#
.SYNOPSIS
    Deploy the benchmark to a remote GPU server, run it via Apptainer, fetch results.

.DESCRIPTION
    Windows/PowerShell version using Apptainer instead of Docker (no root required
    on the server). Uses scp (ships with Windows OpenSSH; no rsync needed).

    1. Copies code files to the server (always — they are small).
    2. Copies data/ only if the file count differs from the server.
    3. Runs server_run.sh on the server (builds images on first run,
       starts two Ollama instances (one per GPU), runs benchmark.py).
    4. Copies benchmark_results/ back to this machine.

    Server prereqs: Apptainer with fakeroot configured, NVIDIA driver.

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

    [string]$RemoteDir = "~/mipropaper",

    # Dodatni argumenti za benchmark.py, npr. "--force" ili "--models qwen3-vl:8b"
    [string]$BenchArgs = ""
)

$ErrorActionPreference = "Stop"
$StartTime = Get-Date

# Helper functions — opcije su inlinane da rade u svim verzijama PowerShella.
#   StrictHostKeyChecking=accept-new  — auto-prihvaća novi host key, bez interaktivnog prompta
#   BatchMode=yes                     — gasi sve interaktivne upite (zahtijeva key auth)
function Invoke-SSH { param([string]$Cmd)
    $out = ssh -o StrictHostKeyChecking=accept-new -o BatchMode=yes $Remote $Cmd
    if ($LASTEXITCODE -ne 0) {
        throw "SSH neuspješan (exit $LASTEXITCODE). Ako je 'Permission denied', pokreni: .\setup_ssh_key.ps1 $Remote"
    }
    $out }
function Invoke-SCP { param([string[]]$Src, [string]$Dest, [switch]$Recurse)
    if ($Recurse) { scp -o StrictHostKeyChecking=accept-new -o BatchMode=yes -q -r $Src $Dest }
    else          { scp -o StrictHostKeyChecking=accept-new -o BatchMode=yes -q    $Src $Dest }
    if ($LASTEXITCODE -ne 0) {
        throw "SCP neuspješan (exit $LASTEXITCODE): $($Src -join ', ') -> $Dest"
    } }

function Write-Step { param([int]$n, [int]$total, [string]$msg)
    Write-Host "[$n/$total] $msg" -ForegroundColor Cyan }
function Write-Ok   { param([string]$msg)
    Write-Host "    v $msg" -ForegroundColor Green }
function Write-Skip { param([string]$msg)
    Write-Host "    ~ $msg" -ForegroundColor Yellow }

# Code files — always copy (tiny, <100 KB total)
$codeFiles = @(
    "analyze_lift.py",
    "benchmark.py",
    "taxonomy.py",
    "evaluate.py",
    "benchmark.def",
    "requirements.txt",
    "server_run.sh"
)

# ---------------------------------------------------------------------------
Write-Step 1 4 "Priprema remote direktorija"
Invoke-SSH "mkdir -p $RemoteDir"
Write-Ok "Direktorij spreman: $RemoteDir"

# ---------------------------------------------------------------------------
Write-Step 2 4 "Kopiranje koda ($($codeFiles.Count) fajlova)"
Invoke-SCP $codeFiles "${Remote}:${RemoteDir}/"
Write-Ok "Kod kopiran."

# ---------------------------------------------------------------------------
Write-Step 3 4 "Provjera data/"
$localCount = (Get-ChildItem "data" -File -Recurse -ErrorAction SilentlyContinue).Count
$remoteCount = [int](Invoke-SSH "find $RemoteDir/data -type f 2>/dev/null | wc -l")

if ($localCount -ne $remoteCount) {
    Write-Host "    Kopiranje data/ (lokalno: $localCount, server: $remoteCount)..." -ForegroundColor Cyan
    Invoke-SCP @("data") "${Remote}:${RemoteDir}/" -Recurse
    Write-Ok "data/ sinkroniziran ($localCount fajlova)."
} else {
    Write-Skip "data/ preskočen — $localCount fajlova nepromijenjeno."
    # Broj fajlova ne hvata izmjene sadržaja — labels.csv (anotacije) se zato
    # kopira uvijek, sitan je.
    if (Test-Path "data/labels.csv") {
        Invoke-SCP @("data/labels.csv") "${Remote}:${RemoteDir}/data/"
        Write-Ok "data/labels.csv osvježen."
    }
}

# ---------------------------------------------------------------------------
Write-Step 4 4 "Pokretanje benchmarka na serveru"
Write-Host "    (prvi put: build benchmark.sif + pull modeli — može trajati dulje)" -ForegroundColor Yellow
Invoke-SSH "bash $RemoteDir/server_run.sh $RemoteDir $BenchArgs"

# ---------------------------------------------------------------------------
Write-Host ""
Write-Host "Preuzimanje rezultata..." -ForegroundColor Cyan
$remoteResultsExist = (Invoke-SSH "test -d $RemoteDir/benchmark_results && echo yes || echo no").Trim()
if ($remoteResultsExist -ne "yes") {
    Write-Host "    GREŠKA: benchmark_results ne postoji na serveru — benchmark nije uspio." -ForegroundColor Red
    exit 1
}
New-Item -ItemType Directory -Force -Path "benchmark_results" | Out-Null
Invoke-SCP @("${Remote}:${RemoteDir}/benchmark_results") "." -Recurse

$elapsed = [int]((Get-Date) - $StartTime).TotalSeconds
Write-Host ""
Write-Host "Gotovo za ${elapsed}s. Rezultati u .\benchmark_results\ (summary.csv)." -ForegroundColor Green
