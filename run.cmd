@echo off
rem Start SKY-CAE from the source tree. Works from Explorer (double-click) and from any shell.
rem Arguments are passed through: run.cmd part.step | project.skycae.json [--batch]
cd /d "%~dp0"
set PYTHONDONTWRITEBYTECODE=1
".venv\Scripts\python.exe" -m cfem.app %*
if errorlevel 1 pause
