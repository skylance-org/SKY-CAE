# Make the shareable standalone package from dist\SKY-CAE (run build.ps1 first):
#   share\SKY-CAE_<version>_win64.zip   containing one folder "SKY-CAE" (copy anywhere, start SKY-CAE.exe)
# The program's own runs folder (logs, results of this PC) is left out.
Set-Location $PSScriptRoot
$ErrorActionPreference = "Stop"
$ver = (Select-String -Path "cfem\__init__.py" -Pattern '__version__\s*=\s*"([^"]+)"').Matches[0].Groups[1].Value
if (-not (Test-Path "dist\SKY-CAE\SKY-CAE.exe")) { Write-Host "dist\SKY-CAE\SKY-CAE.exe missing: run build.ps1 first"; exit 1 }
$share = Join-Path $PSScriptRoot "share"
$stage = Join-Path $share "_stage"
$zip = Join-Path $share "SKY-CAE_$($ver)_win64.zip"
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory -Force (Join-Path $stage "SKY-CAE") | Out-Null
robocopy "dist\SKY-CAE" (Join-Path $stage "SKY-CAE") /E /XD runs /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) { Write-Host "copy failed (robocopy $LASTEXITCODE)"; exit 1 }
Copy-Item "packaging\START HERE - LIES MICH.txt", "packaging\Create desktop shortcut.cmd" (Join-Path $stage "SKY-CAE")
Copy-Item "README.md" (Join-Path $stage "SKY-CAE\Manual (README).md")
foreach ($need in "SKY-CAE.exe", "_internal\solver\su2\SU2_CFD.exe", "_internal\solver\su2\mpiexec.exe",
                  "_internal\solver\su2\smpd.exe", "_internal\solver\su2\msmpi.dll", "_internal\solver\ccx\ccx.exe") {
    if (-not (Test-Path (Join-Path $stage "SKY-CAE\$need"))) { Write-Host "MISSING in the package: $need"; exit 1 }
}
if (Test-Path $zip) { Remove-Item $zip -Force }
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory($stage, $zip, [System.IO.Compression.CompressionLevel]::Optimal, $false)
$n = (Get-ChildItem $stage -Recurse -File | Measure-Object).Count
$mb = [math]::Round((Get-ChildItem $stage -Recurse -File | Measure-Object Length -Sum).Sum / 1MB)
Remove-Item $stage -Recurse -Force
Write-Host "Package: $zip  ($([math]::Round((Get-Item $zip).Length / 1MB)) MB zipped, $mb MB unpacked, $n files, version $ver)"
