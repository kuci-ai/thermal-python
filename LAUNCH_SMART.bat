@echo off
echo Smart Thermal Viewer Launcher
echo ============================
echo.

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python is not installed or not in PATH
    echo Please install Python and try again
    pause
    exit /b 1
)

REM Check if thermal pipeline exists
if not exist "thermal_pipeline_hottest.py" (
    echo Error: thermal_pipeline_hottest.py not found
    echo Please make sure you're in the correct directory
    pause
    exit /b 1
)

REM Launch the viewer
echo Launching Smart Thermal Viewer...
python launch_smart_viewer.py

pause
