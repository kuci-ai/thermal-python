#!/usr/bin/env python3
"""
Smart Thermal Viewer
-------------------
A focused thermal analysis viewer with:
1. Smart image viewer for results
2. Simple table for hotspot statistics
3. CSV file upload functionality
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import os
import sys
import subprocess
import threading
import tempfile
from pathlib import Path

# Try to import optional dependencies
try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False

try:
    from PIL import Image, ImageTk
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

class SmartThermalViewer:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Thermal Viewer")
        self.root.geometry("1000x700")
        self.root.minsize(800, 600)
        
        # Data storage
        self.current_folder = None
        self.image_files = []
        self.csv_data = None
        self.current_image_index = 0
        self.processing_thread = None
        self.is_processing = False
        self.csv_file_path = None
        
        # Create GUI
        self.create_widgets()
        
    def create_widgets(self):
        # Main container
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Top control panel
        self.create_control_panel(main_frame)
        
        # Main content area
        content_frame = ttk.Frame(main_frame)
        content_frame.pack(fill=tk.BOTH, expand=True, pady=(10, 0))
        
        # Left panel - Smart image viewer
        self.create_image_viewer(content_frame)
        
        # Right panel - Results table
        self.create_results_table(content_frame)
        
    def create_control_panel(self, parent):
        """Create control panel for CSV upload and processing"""
        control_frame = ttk.LabelFrame(parent, text="Thermal Analysis Controls", padding="10")
        control_frame.pack(fill=tk.X)
        
        # CSV Upload section
        upload_frame = ttk.Frame(control_frame)
        upload_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(upload_frame, text="CSV File:").pack(side=tk.LEFT, padx=(0, 10))
        
        self.csv_file_label = ttk.Label(upload_frame, text="No file selected", foreground="gray")
        self.csv_file_label.pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Button(upload_frame, text="Select CSV", 
                  command=self.select_csv_file).pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Button(upload_frame, text="Process", 
                  command=self.process_csv_file).pack(side=tk.LEFT, padx=(0, 20))
        
        # Parameters section
        params_frame = ttk.Frame(control_frame)
        params_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(params_frame, text="Parameters:").pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Label(params_frame, text="Sigma:").pack(side=tk.LEFT, padx=(0, 5))
        self.sigma_var = tk.StringVar(value="1.0")
        ttk.Entry(params_frame, textvariable=self.sigma_var, width=6).pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Label(params_frame, text="Gradient %:").pack(side=tk.LEFT, padx=(0, 5))
        self.grad_var = tk.StringVar(value="97")
        ttk.Entry(params_frame, textvariable=self.grad_var, width=6).pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Label(params_frame, text="Min Area:").pack(side=tk.LEFT, padx=(0, 5))
        self.area_var = tk.StringVar(value="50")
        ttk.Entry(params_frame, textvariable=self.area_var, width=6).pack(side=tk.LEFT, padx=(0, 20))
        
        # Results folder selection
        results_frame = ttk.Frame(control_frame)
        results_frame.pack(fill=tk.X)
        
        ttk.Label(results_frame, text="Results:").pack(side=tk.LEFT, padx=(0, 10))
        
        self.folder_label = ttk.Label(results_frame, text="No folder selected")
        self.folder_label.pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Button(results_frame, text="Select Folder", 
                  command=self.select_results_folder).pack(side=tk.LEFT, padx=(0, 20))
        
        # Progress bar
        self.progress_frame = ttk.Frame(control_frame)
        self.progress_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.progress_label = ttk.Label(self.progress_frame, text="Ready")
        self.progress_label.pack(side=tk.LEFT)
        
        self.progress_bar = ttk.Progressbar(self.progress_frame, mode='indeterminate')
        self.progress_bar.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(10, 0))
        
    def create_image_viewer(self, parent):
        """Create smart image viewer"""
        image_frame = ttk.LabelFrame(parent, text="Smart Image Viewer", padding="10")
        image_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Image navigation controls
        nav_frame = ttk.Frame(image_frame)
        nav_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(nav_frame, text="◀ Previous", 
                  command=self.prev_image).pack(side=tk.LEFT, padx=(0, 10))
        
        self.image_label = ttk.Label(nav_frame, text="No images")
        self.image_label.pack(side=tk.LEFT, padx=10)
        
        ttk.Button(nav_frame, text="Next ▶", 
                  command=self.next_image).pack(side=tk.LEFT, padx=(10, 0))
        
        # Image display area
        self.image_canvas = tk.Canvas(image_frame, bg='white', height=400)
        self.image_canvas.pack(fill=tk.BOTH, expand=True)
        
        # Scrollbars for image
        v_scrollbar = ttk.Scrollbar(image_frame, orient=tk.VERTICAL, command=self.image_canvas.yview)
        h_scrollbar = ttk.Scrollbar(image_frame, orient=tk.HORIZONTAL, command=self.image_canvas.xview)
        self.image_canvas.configure(yscrollcommand=v_scrollbar.set, xscrollcommand=h_scrollbar.set)
        
        v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
        
        # Image info panel
        info_frame = ttk.Frame(image_frame)
        info_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.image_info_label = ttk.Label(info_frame, text="No image loaded", 
                                         font=('Arial', 9), foreground="gray")
        self.image_info_label.pack()
        
    def create_results_table(self, parent):
        """Create simple results table"""
        table_frame = ttk.LabelFrame(parent, text="Hotspot Results", padding="10")
        table_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Table controls
        controls_frame = ttk.Frame(table_frame)
        controls_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(controls_frame, text="Hotspots Found:").pack(side=tk.LEFT, padx=(0, 10))
        
        self.hotspot_count_label = ttk.Label(controls_frame, text="0", 
                                            font=('Arial', 10, 'bold'))
        self.hotspot_count_label.pack(side=tk.LEFT, padx=(0, 20))
        
        # Results table
        self.create_table(table_frame)
        
    def create_table(self, parent):
        """Create the results table"""
        # Table frame
        table_container = ttk.Frame(parent)
        table_container.pack(fill=tk.BOTH, expand=True)
        
        # Create treeview for table
        columns = ('ID', 'Area (px)', 'Tmax (°C)', 'Tmean (°C)', 'Tbg (°C)', 'ΔT (°C)', 'Row', 'Col')
        self.results_tree = ttk.Treeview(table_container, columns=columns, show='headings', height=15)
        
        # Configure columns
        column_widths = {'ID': 40, 'Area (px)': 70, 'Tmax (°C)': 80, 'Tmean (°C)': 80, 
                        'Tbg (°C)': 80, 'ΔT (°C)': 70, 'Row': 50, 'Col': 50}
        
        for col in columns:
            self.results_tree.heading(col, text=col)
            self.results_tree.column(col, width=column_widths[col], minwidth=40)
        
        # Scrollbar for table
        table_scrollbar = ttk.Scrollbar(table_container, orient=tk.VERTICAL, command=self.results_tree.yview)
        self.results_tree.configure(yscrollcommand=table_scrollbar.set)
        
        # Pack table and scrollbar
        self.results_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        table_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Bind selection event
        self.results_tree.bind('<<TreeviewSelect>>', self.on_hotspot_select)
        
    def select_csv_file(self):
        """Select CSV file for processing"""
        file_path = filedialog.askopenfilename(
            title="Select CSV File for Thermal Analysis",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if file_path:
            self.csv_file_path = file_path
            filename = os.path.basename(file_path)
            self.csv_file_label.config(text=filename, foreground="black")
            
    def select_results_folder(self):
        """Select results folder to view"""
        folder = filedialog.askdirectory(title="Select Results Folder")
        if folder:
            self.current_folder = folder
            self.folder_label.config(text=os.path.basename(folder))
            self.load_results()
            
    def process_csv_file(self):
        """Process the selected CSV file"""
        if not self.csv_file_path:
            messagebox.showerror("Error", "Please select a CSV file first")
            return
            
        if not os.path.exists("thermal_pipeline_hottest.py"):
            messagebox.showerror("Error", "thermal_pipeline_hottest.py not found in current directory")
            return
            
        if self.is_processing:
            messagebox.showwarning("Warning", "Processing is already in progress")
            return
            
        # Create temporary output directory
        self.temp_output_dir = tempfile.mkdtemp(prefix="thermal_analysis_")
        
        # Start processing
        self.is_processing = True
        self.progress_bar.start()
        self.progress_label.config(text="Processing thermal data...")
        
        self.processing_thread = threading.Thread(target=self.run_thermal_pipeline, daemon=True)
        self.processing_thread.start()
        
    def run_thermal_pipeline(self):
        """Run the thermal pipeline in background thread"""
        try:
            cmd = [
                sys.executable, "thermal_pipeline_hottest.py",
                self.csv_file_path,
                "--outdir", self.temp_output_dir,
                "--gaussian-sigma", self.sigma_var.get(),
                "--grad-pctl", self.grad_var.get(),
                "--region-min-area", self.area_var.get()
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=os.getcwd())
            self.root.after(0, self.pipeline_finished, result)
            
        except Exception as e:
            self.root.after(0, self.pipeline_error, str(e))
            
    def pipeline_finished(self, result):
        """Handle pipeline completion"""
        self.is_processing = False
        self.progress_bar.stop()
        
        if result.returncode == 0:
            self.progress_label.config(text="Processing completed successfully!")
            
            # Load the results
            self.current_folder = self.temp_output_dir
            self.folder_label.config(text=os.path.basename(self.temp_output_dir))
            self.load_results()
            
            messagebox.showinfo("Success", "Thermal analysis completed successfully!")
            
        else:
            self.progress_label.config(text="Processing failed")
            messagebox.showerror("Error", f"Pipeline failed:\n{result.stderr}")
            
    def pipeline_error(self, error_msg):
        """Handle pipeline error"""
        self.is_processing = False
        self.progress_bar.stop()
        self.progress_label.config(text="Processing error")
        messagebox.showerror("Error", f"Processing error: {error_msg}")
        
    def load_results(self):
        """Load results from the current folder"""
        if not self.current_folder:
            return
            
        # Find image files
        self.image_files = []
        image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.gif')
        
        try:
            for file in os.listdir(self.current_folder):
                if file.lower().endswith(image_extensions):
                    self.image_files.append(file)
            
            self.image_files.sort()
        except Exception as e:
            messagebox.showerror("Error", f"Could not read directory: {e}")
            return
        
        # Load CSV data
        csv_path = os.path.join(self.current_folder, "hotspot_stats.csv")
        if os.path.exists(csv_path) and PANDAS_AVAILABLE:
            try:
                self.csv_data = pd.read_csv(csv_path)
                self.populate_results_table()
            except Exception as e:
                messagebox.showerror("Error", f"Could not load CSV: {e}")
                self.csv_data = None
        else:
            self.csv_data = None
            if not PANDAS_AVAILABLE:
                messagebox.showwarning("Warning", "Pandas not available - CSV viewing disabled")
            
        # Display first image
        if self.image_files and PIL_AVAILABLE:
            self.current_image_index = 0
            self.display_current_image()
        else:
            self.image_label.config(text="No images found")
            self.image_info_label.config(text="No images available")
            if not PIL_AVAILABLE:
                messagebox.showwarning("Warning", "PIL not available - image viewing disabled")
                
    def populate_results_table(self):
        """Populate the results table with hotspot data"""
        if self.csv_data is None:
            return
            
        # Clear existing data
        for item in self.results_tree.get_children():
            self.results_tree.delete(item)
            
        # Add data to table
        for index, row in self.csv_data.iterrows():
            values = (
                int(row['ID']),
                int(row['area_px']),
                f"{row['Tmax_C']:.2f}",
                f"{row['Tmean_C']:.2f}",
                f"{row['Tbg_C']:.2f}",
                f"{row['DeltaT_C']:.2f}",
                int(row['row']),
                int(row['col'])
            )
            self.results_tree.insert('', 'end', values=values)
            
        # Update hotspot count
        self.hotspot_count_label.config(text=str(len(self.csv_data)))
        
    def display_current_image(self):
        """Display the current image in the viewer"""
        if not self.image_files or self.current_image_index >= len(self.image_files) or not PIL_AVAILABLE:
            return
            
        image_file = self.image_files[self.current_image_index]
        image_path = os.path.join(self.current_folder, image_file)
        
        try:
            # Load image
            img = Image.open(image_path)
            
            # Calculate display size (max 600x400 while maintaining aspect ratio)
            max_width, max_height = 600, 400
            img_width, img_height = img.size
            
            scale = min(max_width/img_width, max_height/img_height, 1.0)
            new_width = int(img_width * scale)
            new_height = int(img_height * scale)
            
            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            self.photo = ImageTk.PhotoImage(img)
            
            # Clear canvas and display image
            self.image_canvas.delete("all")
            self.image_canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
            
            # Update scroll region
            self.image_canvas.configure(scrollregion=self.image_canvas.bbox("all"))
            
            # Update labels
            self.image_label.config(text=f"Image {self.current_image_index + 1} of {len(self.image_files)}")
            self.image_info_label.config(text=f"{image_file} ({img_width}x{img_height})")
            
        except Exception as e:
            messagebox.showerror("Error", f"Could not load image {image_file}: {e}")
            
    def prev_image(self):
        """Go to previous image"""
        if self.image_files and self.current_image_index > 0:
            self.current_image_index -= 1
            self.display_current_image()
            
    def next_image(self):
        """Go to next image"""
        if self.image_files and self.current_image_index < len(self.image_files) - 1:
            self.current_image_index += 1
            self.display_current_image()
            
    def on_hotspot_select(self, event):
        """Handle hotspot selection in table"""
        selection = self.results_tree.selection()
        if selection:
            item = self.results_tree.item(selection[0])
            values = item['values']
            if values:
                hotspot_id = values[0]
                row = values[6]
                col = values[7]
                tmax = values[2]
                
                # Update image info with hotspot details
                self.image_info_label.config(
                    text=f"Hotspot ID {hotspot_id}: Tmax={tmax}°C at ({row},{col})"
                )

def main():
    try:
        root = tk.Tk()
        app = SmartThermalViewer(root)
        root.mainloop()
    except Exception as e:
        print(f"Error starting application: {e}")
        input("Press Enter to exit...")

if __name__ == "__main__":
    main()
