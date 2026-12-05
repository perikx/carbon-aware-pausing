@echo off
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0uni_ergebnisse_holen.ps1" %*
echo.
pause
