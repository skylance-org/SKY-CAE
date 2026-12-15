@echo off
rem Creates a desktop shortcut to SKY-CAE.exe in this folder.
powershell -NoProfile -ExecutionPolicy Bypass -Command "$d = '%~dp0'; $s = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path ([Environment]::GetFolderPath('Desktop')) 'SKY-CAE.lnk')); $s.TargetPath = (Join-Path $d 'SKY-CAE.exe'); $s.WorkingDirectory = $d; $s.Save()"
if errorlevel 1 (echo Could not create the shortcut.) else (echo Shortcut "SKY-CAE" created on the desktop.)
pause
