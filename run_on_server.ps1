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
    .\run_on_server.ps1 korisnik@gpu-box -Detach     # run u pozadini, laptop se gasi
    .\run_on_server.ps1 korisnik@gpu-box -Status     # kako napreduje?
    .\run_on_server.ps1 korisnik@gpu-box -Fetch      # preuzmi rezultate kad je gotovo
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$Remote,

    [string]$RemoteDir = "~/mipropaper",

    # Dodatni argumenti za benchmark.py, npr. "--force" ili "--models qwen3-vl:8b"
    [string]$BenchArgs = "",

    # Deploy + pokreni benchmark pod nohup na serveru pa odmah izađi.
    [switch]$Detach,

    # Samo provjeri stanje pozadinskog runa (pid, broj rezultata, rep loga).
    [switch]$Status,

    # Samo preuzmi benchmark_results/ (bez deploya i bez pokretanja).
    [switch]$Fetch,

    # Prije sinkronizacije obriši remote data/ i benchmark_results/
    # (potrebno jednom nakon preimenovanja/brisanja videa - scp inače merga).
    [switch]$CleanRemote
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

function Get-Results {
    Write-Host ""
    Write-Host "Preuzimanje rezultata..." -ForegroundColor Cyan
    $remoteResultsExist = (Invoke-SSH "test -d $RemoteDir/benchmark_results && echo yes || echo no").Trim()
    if ($remoteResultsExist -ne "yes") {
        Write-Host "    GREŠKA: benchmark_results ne postoji na serveru — benchmark nije uspio." -ForegroundColor Red
        exit 1
    }
    New-Item -ItemType Directory -Force -Path "benchmark_results" | Out-Null
    Invoke-SCP @("${Remote}:${RemoteDir}/benchmark_results") "." -Recurse
    Write-Ok "Rezultati u .\benchmark_results\ (summary.csv)."
}

# VAŽNO: Windows ssh.exe + PowerShell 5.1 GUTAJU ugniježđene dvostruke
# navodnike u argumentima — remote bash naredbe zato NE SMIJU sadržavati
# dvostruke navodnike ni zagrade izvan $(...). Drži ih quote-free.
# [s] trik: regex ne matcha vlastitu naredbu koja sadrži taj string.
$probeRunning = 'if pgrep -f [s]erver_run.sh >/dev/null 2>&1; then echo yes; else echo no; fi'

# ---------------------------------------------------------------------------
# -Status / -Fetch: bez deploya, samo pogled/preuzimanje
# ---------------------------------------------------------------------------
if ($Status) {
    $cmd = "cd $RemoteDir 2>/dev/null || exit 0; " +
        'echo === STANJE ===; pgrep -af [s]erver_run.sh || echo nije aktivan; ' +
        'echo === Gotovih JSON rezultata ===; ls benchmark_results/*.json 2>/dev/null | wc -l; ' +
        'echo === bench.log, zadnjih 10 linija ===; tail -n 10 bench.log 2>/dev/null || echo nema bench.log'
    Invoke-SSH $cmd | Write-Host
    exit 0
}
if ($Fetch) {
    $running = (Invoke-SSH "cd $RemoteDir 2>/dev/null; $probeRunning").Trim()
    if ($running -eq "yes") {
        Write-Skip "Run još traje — preuzimam djelomične rezultate (resume ih kasnije dovrši)."
    }
    Get-Results
    exit 0
}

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

if ($CleanRemote) {
    $running = (Invoke-SSH "cd $RemoteDir 2>/dev/null; $probeRunning").Trim()
    if ($running -eq "yes") {
        Write-Host "    GREŠKA: benchmark trenutno radi na serveru — ne brišem. (-Status za detalje)" -ForegroundColor Red
        exit 1
    }
    Invoke-SSH "rm -rf $RemoteDir/data $RemoteDir/benchmark_results"
    Write-Ok "Remote data/ i benchmark_results/ obrisani."
}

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
if ($Detach) {
    $running = (Invoke-SSH "cd $RemoteDir 2>/dev/null; $probeRunning").Trim()
    if ($running -eq "yes") {
        Write-Host "    GREŠKA: benchmark već radi na serveru. (-Status za detalje)" -ForegroundColor Red
        exit 1
    }
    $cmd = "cd $RemoteDir && nohup bash server_run.sh $RemoteDir $BenchArgs > bench.log 2>&1 < /dev/null " +
        '& echo $! > bench.pid; sleep 1; echo pid:; cat bench.pid'
    Invoke-SSH $cmd | Write-Host
    Write-Ok "Benchmark radi u pozadini na serveru — laptop se smije ugasiti."
    Write-Host ""
    Write-Host "Provjera:    .\run_on_server.ps1 $Remote -Status" -ForegroundColor Cyan
    Write-Host "Preuzimanje: .\run_on_server.ps1 $Remote -Fetch" -ForegroundColor Cyan
    exit 0
}
Write-Host "    (prvi put: build benchmark.sif + pull modeli — može trajati dulje)" -ForegroundColor Yellow
Invoke-SSH "bash $RemoteDir/server_run.sh $RemoteDir $BenchArgs"

# ---------------------------------------------------------------------------
Get-Results

$elapsed = [int]((Get-Date) - $StartTime).TotalSeconds
Write-Host ""
Write-Host "Gotovo za ${elapsed}s." -ForegroundColor Green
