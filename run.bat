@echo off
REM Launch the Extract360 GUI
cd /d "%~dp0"
python gui.py
if errorlevel 1 pause
