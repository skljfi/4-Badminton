@echo off
setlocal
cd /d "%~dp0"
echo Good Badminton - One-click installer
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install_launcher.ps1"
if errorlevel 1 (
  echo.
  echo Installation failed. See the message above.
  pause
  exit /b 1
)
echo.
echo Installation completed in the selected directory.
pause
