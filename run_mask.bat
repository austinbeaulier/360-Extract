@echo off
REM Launch the Mask360 GUI
cd /d "%~dp0"
python mask_gui.py
if errorlevel 1 pause
