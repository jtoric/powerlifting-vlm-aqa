# prep_videos.ps1 - normalizira videe u data/ na 1080p/30 H.264 mp4.
#
# Za svaki video u data/ koji NIJE (mp4 + h264 + visina <= 1080 + fps <= 30):
#   ffmpeg: downscale na max 1080 visine (nikad upscale), -r 30,
#   libx264 crf 23, bez zvuka (-an)
#   original se premjesti u raw_videos/ (gitignoreano).
# Nakon toga pokrenuti: python taxonomy.py init  (počisti stare retke, doda nove).
#
# Usage: .\prep_videos.ps1 [-DryRun]

param(
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$DataDir = Join-Path $PSScriptRoot "data"
$RawDir = Join-Path $PSScriptRoot "raw_videos"

function Find-Tool([string]$Name) {
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $hit = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet\Packages" `
        -Filter "$Name.exe" -Recurse -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($hit) { return $hit.FullName }
    throw "$Name nije pronadjen - instaliraj: winget install -e --id Gyan.FFmpeg"
}

$ffmpeg = Find-Tool "ffmpeg"
$ffprobe = Find-Tool "ffprobe"

if (-not (Test-Path $RawDir)) {
    New-Item -ItemType Directory $RawDir | Out-Null
}

$exts = @(".mp4", ".mov", ".avi", ".mkv", ".webm")  # = taxonomy.VIDEO_EXTENSIONS
$videos = Get-ChildItem $DataDir -File |
    Where-Object { $exts -contains $_.Extension.ToLower() } |
    Sort-Object Name

$converted = 0
$skipped = 0
$failed = 0

foreach ($v in $videos) {
    $json = & $ffprobe -v error -select_streams v:0 `
        -show_entries "stream=codec_name,width,height,avg_frame_rate" `
        -of json $v.FullName | ConvertFrom-Json
    $s = $json.streams[0]
    if (-not $s) {
        Write-Warning "$($v.Name): ffprobe ne vidi video stream, preskacem"
        $failed++
        continue
    }
    $num, $den = $s.avg_frame_rate -split "/"
    $fps = if ([double]$den -ne 0) { [double]$num / [double]$den } else { 0 }

    $ok = ($v.Extension -ieq ".mp4") -and
          ($s.codec_name -eq "h264") -and
          ([int]$s.height -le 1080) -and
          ($fps -le 30.5)
    if ($ok) {
        $skipped++
        continue
    }

    $outName = [IO.Path]::GetFileNameWithoutExtension($v.Name) + ".mp4"
    $outPath = Join-Path $DataDir $outName
    if (($outName -ne $v.Name) -and (Test-Path $outPath)) {
        Write-Warning "$($v.Name): cilj $outName vec postoji, preskacem"
        $failed++
        continue
    }

    Write-Host ("{0}  {1}x{2} {3} {4:0.#}fps -> {5}" -f `
        $v.Name, $s.width, $s.height, $s.codec_name, $fps, $outName)
    if ($DryRun) {
        $converted++
        continue
    }

    $tmp = Join-Path $DataDir ("_tmp_" + $outName)
    & $ffmpeg -y -v error -i $v.FullName `
        -vf "scale=-2:'2*trunc(min(1080,ih)/2)'" -r 30 `
        -c:v libx264 -crf 23 -pix_fmt yuv420p -movflags +faststart `
        -an $tmp
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $tmp)) {
        Write-Warning "$($v.Name): ffmpeg pukao (exit $LASTEXITCODE)"
        if (Test-Path $tmp) { Remove-Item $tmp }
        $failed++
        continue
    }
    Move-Item $v.FullName (Join-Path $RawDir $v.Name)
    Move-Item $tmp $outPath
    $converted++
}

$verb = if ($DryRun) { "za konverziju" } else { "konvertirano" }
Write-Host ""
Write-Host "$verb $converted, vec ok $skipped, preskoceno/greske $failed"
if (-not $DryRun -and $converted -gt 0) {
    Write-Host "Sada: python taxonomy.py init"
}
