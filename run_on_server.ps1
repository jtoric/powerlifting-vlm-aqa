<#
.SYNOPSIS
    Deploy the benchmark to a remote GPU server, run it, fetch the results.

.DESCRIPTION
    Windows/PowerShell deploy script. Uses scp (ships with Windows OpenSSH;
    no rsync needed). The server side (server_run.sh) picks Apptainer or a
    native Ollama install automatically.

    1. Copies the code files to the server (always - they are small).
    2. Copies data/ only if the file count differs from the server;
       data/labels.csv (annotations) is copied on every run regardless.
    3. Runs server_run.sh on the server (first run: builds images / installs
       Ollama, pulls models; then starts one Ollama instance per GPU and runs
       benchmark.py).
    4. Copies benchmark_results/ back to this machine.

    Server prerequisites: NVIDIA driver, plus either Apptainer (with fakeroot)
    or plain user-level disk space for a native Ollama install.

.PARAMETER Remote
    SSH target, e.g. user@host. Passwordless key auth is required
    (one-time setup: .\setup_ssh_key.ps1 user@host).

.PARAMETER RemoteDir
    Directory on the server to deploy into. Defaults to ~/mipropaper.

.PARAMETER BenchArgs
    Extra arguments passed to benchmark.py, e.g. "--force" or
    "--models qwen3-vl:32b" or "--fps 1 5 --videos sq0*.mp4".

.EXAMPLE
    .\run_on_server.ps1 user@gpu-box
    .\run_on_server.ps1 user@gpu-box -Detach       # run in background, laptop may sleep
    .\run_on_server.ps1 user@gpu-box -Status       # progress of a detached run
    .\run_on_server.ps1 user@gpu-box -Fetch        # download results afterwards
    .\run_on_server.ps1 user@gpu-box -CleanRemote  # wipe remote data/ + results first
#>

param(
    [Parameter(Mandatory = $true)]
    [string]$Remote,

    [string]$RemoteDir = "~/mipropaper",

    # Extra arguments for benchmark.py, e.g. "--force" or "--models qwen3-vl:8b"
    [string]$BenchArgs = "",

    # Deploy + start the benchmark under nohup on the server, then exit.
    [switch]$Detach,

    # Only report the state of a detached run (process, result count, log tail).
    [switch]$Status,

    # Only download benchmark_results/ (no deploy, no run).
    [switch]$Fetch,

    # Delete remote data/ and benchmark_results/ before syncing. REQUIRED once
    # after renaming or deleting videos: scp merges directories, and the
    # file-count check below cannot see renames, so stale files would survive
    # and reappear in the next fetch.
    [switch]$CleanRemote
)

$ErrorActionPreference = "Stop"
$StartTime = Get-Date

# Helper functions - ssh options are inlined so they work on every PowerShell.
#   StrictHostKeyChecking=accept-new  - accept a new host key without prompting
#   BatchMode=yes                     - no interactive prompts (requires key auth)
function Invoke-SSH { param([string]$Cmd)
    $out = ssh -o StrictHostKeyChecking=accept-new -o BatchMode=yes $Remote $Cmd
    if ($LASTEXITCODE -ne 0) {
        throw "SSH failed (exit $LASTEXITCODE). If 'Permission denied', run: .\setup_ssh_key.ps1 $Remote"
    }
    $out }
function Invoke-SCP { param([string[]]$Src, [string]$Dest, [switch]$Recurse)
    if ($Recurse) { scp -o StrictHostKeyChecking=accept-new -o BatchMode=yes -q -r $Src $Dest }
    else          { scp -o StrictHostKeyChecking=accept-new -o BatchMode=yes -q    $Src $Dest }
    if ($LASTEXITCODE -ne 0) {
        throw "SCP failed (exit $LASTEXITCODE): $($Src -join ', ') -> $Dest"
    } }

function Write-Step { param([int]$n, [int]$total, [string]$msg)
    Write-Host "[$n/$total] $msg" -ForegroundColor Cyan }
function Write-Ok   { param([string]$msg)
    Write-Host "    v $msg" -ForegroundColor Green }
function Write-Skip { param([string]$msg)
    Write-Host "    ~ $msg" -ForegroundColor Yellow }

function Get-Results {
    Write-Host ""
    Write-Host "Downloading results..." -ForegroundColor Cyan
    $remoteResultsExist = (Invoke-SSH "test -d $RemoteDir/benchmark_results && echo yes || echo no").Trim()
    if ($remoteResultsExist -ne "yes") {
        Write-Host "    ERROR: benchmark_results does not exist on the server - the benchmark did not run." -ForegroundColor Red
        exit 1
    }
    New-Item -ItemType Directory -Force -Path "benchmark_results" | Out-Null
    Invoke-SCP @("${Remote}:${RemoteDir}/benchmark_results") "." -Recurse
    Write-Ok "Results in .\benchmark_results\ (summary.csv)."
}

# IMPORTANT: Windows ssh.exe + PowerShell 5.1 SWALLOW nested double quotes in
# arguments - remote bash commands must therefore contain NO double quotes and
# no parentheses outside $(...). Keep them quote-free.
# The [s] trick: the regex does not match the probe's own command line.
$probeRunning = 'if pgrep -f [s]erver_run.sh >/dev/null 2>&1; then echo yes; else echo no; fi'

# ---------------------------------------------------------------------------
# -Status / -Fetch: no deploy, just inspect / download
# ---------------------------------------------------------------------------
if ($Status) {
    $cmd = "cd $RemoteDir 2>/dev/null || exit 0; " +
        'echo === STATE ===; pgrep -af [s]erver_run.sh || echo not running; ' +
        'echo === Finished JSON results ===; ls benchmark_results/*.json 2>/dev/null | wc -l; ' +
        'echo === bench.log, last 10 lines ===; tail -n 10 bench.log 2>/dev/null || echo no bench.log'
    Invoke-SSH $cmd | Write-Host
    exit 0
}
if ($Fetch) {
    $running = (Invoke-SSH "cd $RemoteDir 2>/dev/null; $probeRunning").Trim()
    if ($running -eq "yes") {
        Write-Skip "Run still in progress - downloading partial results (resume finishes them later)."
    }
    Get-Results
    exit 0
}

# Code files - always copied (tiny, <100 KB total)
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
Write-Step 1 4 "Preparing remote directory"
Invoke-SSH "mkdir -p $RemoteDir"
Write-Ok "Directory ready: $RemoteDir"

if ($CleanRemote) {
    $running = (Invoke-SSH "cd $RemoteDir 2>/dev/null; $probeRunning").Trim()
    if ($running -eq "yes") {
        Write-Host "    ERROR: a benchmark is currently running on the server - not deleting. (-Status for details)" -ForegroundColor Red
        exit 1
    }
    Invoke-SSH "rm -rf $RemoteDir/data $RemoteDir/benchmark_results"
    Write-Ok "Remote data/ and benchmark_results/ deleted."
}

# ---------------------------------------------------------------------------
Write-Step 2 4 "Copying code ($($codeFiles.Count) files)"
Invoke-SCP $codeFiles "${Remote}:${RemoteDir}/"
Write-Ok "Code copied."

# ---------------------------------------------------------------------------
Write-Step 3 4 "Checking data/"
$localCount = (Get-ChildItem "data" -File -Recurse -ErrorAction SilentlyContinue).Count
$remoteCount = [int](Invoke-SSH "find $RemoteDir/data -type f 2>/dev/null | wc -l")

if ($localCount -ne $remoteCount) {
    Write-Host "    Copying data/ (local: $localCount, server: $remoteCount)..." -ForegroundColor Cyan
    Invoke-SCP @("data") "${Remote}:${RemoteDir}/" -Recurse
    Write-Ok "data/ synced ($localCount files)."
} else {
    Write-Skip "data/ skipped - $localCount files unchanged."
    # A file count cannot see content changes - labels.csv (the annotations)
    # is therefore always copied; it is tiny.
    if (Test-Path "data/labels.csv") {
        Invoke-SCP @("data/labels.csv") "${Remote}:${RemoteDir}/data/"
        Write-Ok "data/labels.csv refreshed."
    }
}

# ---------------------------------------------------------------------------
Write-Step 4 4 "Starting the benchmark on the server"
if ($Detach) {
    $running = (Invoke-SSH "cd $RemoteDir 2>/dev/null; $probeRunning").Trim()
    if ($running -eq "yes") {
        Write-Host "    ERROR: a benchmark is already running on the server. (-Status for details)" -ForegroundColor Red
        exit 1
    }
    $cmd = "cd $RemoteDir && nohup bash server_run.sh $RemoteDir $BenchArgs > bench.log 2>&1 < /dev/null " +
        '& echo $! > bench.pid; sleep 1; echo pid:; cat bench.pid'
    Invoke-SSH $cmd | Write-Host
    Write-Ok "Benchmark running in the background on the server - this machine may shut down."
    Write-Host ""
    Write-Host "Progress:  .\run_on_server.ps1 $Remote -Status" -ForegroundColor Cyan
    Write-Host "Download:  .\run_on_server.ps1 $Remote -Fetch" -ForegroundColor Cyan
    exit 0
}
Write-Host "    (first run: image build / Ollama install + model pulls - may take a while)" -ForegroundColor Yellow
Invoke-SSH "bash $RemoteDir/server_run.sh $RemoteDir $BenchArgs"

# ---------------------------------------------------------------------------
Get-Results

$elapsed = [int]((Get-Date) - $StartTime).TotalSeconds
Write-Host ""
Write-Host "Done in ${elapsed}s." -ForegroundColor Green
