@echo off
cd /d "%~dp0"
python App\app.py
if errorlevel 1 pause
