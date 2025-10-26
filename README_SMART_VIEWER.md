# Smart Thermal Viewer

A focused thermal analysis viewer with three key features:

## Features

### 1. Smart Image Viewer
- **Automatic image loading** from thermal analysis results
- **Navigation controls** (Previous/Next buttons)
- **Scrollable display** for large images
- **Image information** showing filename and dimensions
- **Hotspot highlighting** when selecting table rows

### 2. Simple Results Table
- **Hotspot statistics** in an easy-to-read table format
- **Key metrics**: ID, Area, Tmax, Tmean, Tbg, ΔT, Row, Col
- **Interactive selection** - click rows to highlight hotspots
- **Hotspot counter** showing total number found

### 3. CSV File Upload
- **Direct CSV processing** using thermal_pipeline_hottest.py
- **Parameter controls** for sigma, gradient percentile, and minimum area
- **Progress tracking** with visual progress bar
- **Automatic results loading** after processing

## Quick Start

### Option 1: Use Batch File (Windows)
1. Double-click `LAUNCH_SMART.bat`
2. The viewer will launch automatically

### Option 2: Manual Launch
1. Install dependencies: `pip install -r requirements_smart_viewer.txt`
2. Run: `python launch_smart_viewer.py`

## Usage

### Processing New Data
1. Click **"Select CSV"** to choose your thermal data file
2. Adjust parameters if needed (Sigma, Gradient %, Min Area)
3. Click **"Process"** to run thermal analysis
4. Results will automatically load when complete

### Viewing Existing Results
1. Click **"Select Folder"** to choose a results directory
2. Images and hotspot data will load automatically
3. Use navigation buttons to browse images
4. Click table rows to highlight hotspots

## File Structure

The viewer expects results in this format:
```
results_folder/
├── hotspot_stats.csv          # Hotspot data table
├── histogram.png              # Temperature histogram
├── gradient_magnitude.png     # Gradient visualization
├── gradient_smoothed.png      # Smoothed gradient
├── hotspots_overlay.png       # Hotspots on thermal image
├── hotspots_only.png          # Hotspots only
└── thermal_image.png          # Original thermal image
```

## Requirements

- Python 3.7+
- pandas (for CSV handling)
- Pillow (for image display)
- tkinter (usually included with Python)

## Troubleshooting

- **"Pandas not available"**: Install with `pip install pandas`
- **"PIL not available"**: Install with `pip install Pillow`
- **"thermal_pipeline_hottest.py not found"**: Make sure you're in the correct directory
- **Processing fails**: Check that your CSV file is valid thermal data

## Features in Detail

### Smart Image Viewer
- Automatically resizes images to fit display
- Maintains aspect ratio
- Scrollable for large images
- Shows image information and hotspot details

### Results Table
- Displays all hotspot statistics
- Sortable columns
- Click to highlight hotspots
- Shows total count

### CSV Processing
- Integrates directly with thermal_pipeline_hottest.py
- Configurable parameters
- Progress tracking
- Error handling
