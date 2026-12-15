# Build the standalone one-folder app into dist\SKY-CAE.
# PyInstaller's intermediate files go to the temp folder, so the project stays clean.
Set-Location $PSScriptRoot
$env:PYTHONDONTWRITEBYTECODE = "1"
if (-not (Test-Path ".venv\Scripts\pyinstaller.exe")) {
    & ".venv\Scripts\python.exe" -m pip install pyinstaller --quiet
}
$work = Join-Path $env:TEMP "skycae-build"
# PyInstaller logs to stderr; do not let PowerShell treat that as an error, judge by the exit code
$ErrorActionPreference = "Continue"
& ".venv\Scripts\pyinstaller.exe" skycae.spec --noconfirm --clean --log-level WARN --workpath $work
$code = $LASTEXITCODE
Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
Get-ChildItem -Recurse -Directory -Filter "__pycache__" | Where-Object { $_.FullName -notmatch "\\.venv\\" } |
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
if ($code -ne 0) { Write-Host "BUILD FAILED (exit $code)"; exit $code }
Write-Host "Built: $PSScriptRoot\dist\SKY-CAE\SKY-CAE.exe"
