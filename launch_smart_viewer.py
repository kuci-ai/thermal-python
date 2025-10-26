#!/usr/bin/env python3
"""
Smart Thermal Viewer Launcher
----------------------------
Simple launcher for the Smart Thermal Viewer
"""

import os
import sys
import subprocess

def check_dependencies():
    """Check if required dependencies are available"""
    missing = []
    
    try:
        import pandas
    except ImportError:
        missing.append("pandas")
    
    try:
        from PIL import Image
    except ImportError:
        missing.append("Pillow")
    
    if missing:
        print("Missing dependencies:", ", ".join(missing))
        print("Please install them using: pip install", " ".join(missing))
        return False
    
    return True

def main():
    print("Smart Thermal Viewer Launcher")
    print("=" * 30)
    
    # Check dependencies
    if not check_dependencies():
        input("Press Enter to exit...")
        return
    
    # Check if thermal pipeline exists
    if not os.path.exists("thermal_pipeline_hottest.py"):
        print("Error: thermal_pipeline_hottest.py not found in current directory")
        input("Press Enter to exit...")
        return
    
    # Launch the viewer
    try:
        print("Launching Smart Thermal Viewer...")
        subprocess.run([sys.executable, "smart_thermal_viewer.py"])
    except Exception as e:
        print(f"Error launching viewer: {e}")
        input("Press Enter to exit...")

if __name__ == "__main__":
    main()
