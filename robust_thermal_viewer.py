#!/usr/bin/env python3
"""
Robust Thermal Pipeline Results Viewer with CSV Upload
-----------------------------------------------------
A compact, efficient GUI application for thermal analysis
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import os
import sys
import subprocess
import threading
import tempfile
import shutil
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

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

class RobustThermalViewer:
    def __init__(self, root):
        self.root = root
        self.root.title("Enhanced Thermal Analysis Viewer")
        self.root.geometry("450x300")
        self.root.minsize(400, 250)
        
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
        # Main frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=3, pady=3)
        
        # Top frame for controls - single compact row
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill=tk.X, pady=(0, 3))
        
        # CSV Upload (left)
        upload_frame = ttk.Frame(control_frame)
        upload_frame.pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Label(upload_frame, text="CSV:").pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(upload_frame, text="Select", 
                  command=self.select_csv_file).pack(side=tk.LEFT, padx=(0, 5))
        
        self.csv_file_label = ttk.Label(upload_frame, text="None", foreground="gray")
        self.csv_file_label.pack(side=tk.LEFT, padx=(0, 5))
        
        ttk.Button(upload_frame, text="Process", 
                  command=self.process_csv_file).pack(side=tk.LEFT, padx=(0, 10))
        
        # Parameters (center)
        params_frame = ttk.Frame(control_frame)
        params_frame.pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Label(params_frame, text="σ:").pack(side=tk.LEFT, padx=(0, 2))
        self.sigma_var = tk.StringVar(value="1.0")
        ttk.Entry(params_frame, textvariable=self.sigma_var, width=4).pack(side=tk.LEFT, padx=(0, 5))
        
        ttk.Label(params_frame, text="%:").pack(side=tk.LEFT, padx=(0, 2))
        self.grad_var = tk.StringVar(value="97")
        ttk.Entry(params_frame, textvariable=self.grad_var, width=4).pack(side=tk.LEFT, padx=(0, 5))
        
        ttk.Label(params_frame, text="Area:").pack(side=tk.LEFT, padx=(0, 2))
        self.area_var = tk.StringVar(value="50")
        ttk.Entry(params_frame, textvariable=self.area_var, width=4).pack(side=tk.LEFT, padx=(0, 10))
        
        # Results (right)
        results_frame = ttk.Frame(control_frame)
        results_frame.pack(side=tk.RIGHT)
        
        ttk.Button(results_frame, text="Folder", 
                  command=self.select_results_folder).pack(side=tk.LEFT, padx=(0, 5))
        
        self.folder_label = ttk.Label(results_frame, text="None")
        self.folder_label.pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Button(results_frame, text="◀", 
                  command=self.prev_image).pack(side=tk.LEFT, padx=(0, 2))
        
        self.image_label = ttk.Label(results_frame, text="0/0")
        self.image_label.pack(side=tk.LEFT, padx=2)
        
        ttk.Button(results_frame, text="▶", 
                  command=self.next_image).pack(side=tk.LEFT, padx=(2, 0))
        
        # Progress bar
        self.progress_frame = ttk.Frame(main_frame)
        self.progress_frame.pack(fill=tk.X, pady=(0, 3))
        
        self.progress_label = ttk.Label(self.progress_frame, text="Ready", font=('Arial', 8))
        self.progress_label.pack(side=tk.LEFT)
        
        self.progress_bar = ttk.Progressbar(self.progress_frame, mode='indeterminate', height=8)
        self.progress_bar.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(5, 0))
        
        # Main content area - image and data side by side
        content_frame = ttk.Frame(main_frame)
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left panel for image display
        self.image_frame = ttk.Frame(content_frame)
        self.image_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 3))
        
        # Image display area
        self.image_canvas = tk.Canvas(self.image_frame, bg='white')
        self.image_canvas.pack(fill=tk.BOTH, expand=True)
        
        # Scrollbars for image
        v_scrollbar = ttk.Scrollbar(self.image_frame, orient=tk.VERTICAL, command=self.image_canvas.yview)
        h_scrollbar = ttk.Scrollbar(self.image_frame, orient=tk.HORIZONTAL, command=self.image_canvas.xview)
        self.image_canvas.configure(yscrollcommand=v_scrollbar.set, xscrollcommand=h_scrollbar.set)
        
        v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
        
        # Right panel for data - compact tabs
        data_frame = ttk.Frame(content_frame, width=100)
        data_frame.pack(side=tk.RIGHT, fill=tk.Y)
        data_frame.pack_propagate(False)
        
        # Compact notebook
        self.notebook = ttk.Notebook(data_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # CSV data tab
        self.csv_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.csv_frame, text="Stats")
        
        # CSV treeview
        self.csv_tree = ttk.Treeview(self.csv_frame)
        self.csv_tree.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
        
        # CSV scrollbar
        csv_scrollbar = ttk.Scrollbar(self.csv_frame, orient=tk.VERTICAL, command=self.csv_tree.yview)
        csv_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.csv_tree.configure(yscrollcommand=csv_scrollbar.set)
        
        # File list tab
        self.files_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.files_frame, text="Files")
        
        # File list
        self.files_listbox = tk.Listbox(self.files_frame)
        self.files_listbox.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
        self.files_listbox.bind('<<ListboxSelect>>', self.on_file_select)
        
        # File list scrollbar
        files_scrollbar = ttk.Scrollbar(self.files_frame, orient=tk.VERTICAL, command=self.files_listbox.yview)
        files_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.files_listbox.configure(yscrollcommand=files_scrollbar.set)
        
        # Processing log tab
        self.log_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.log_frame, text="Log")
        
        # Log text widget
        self.log_text = tk.Text(self.log_frame, wrap=tk.WORD, height=10)
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
        
        # Log scrollbar
        log_scrollbar = ttk.Scrollbar(self.log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        log_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.configure(yscrollcommand=log_scrollbar.set)
        
        # Status tab
        self.status_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.status_frame, text="Status")
        
        # Status text
        self.status_text = tk.Text(self.status_frame, wrap=tk.WORD, height=10)
        self.status_text.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)
        
        # Initial status
        self.update_status()
        
    def update_status(self):
        """Update the status tab with dependency information"""
        status_info = "Dependency Status:\n"
        status_info += f"✓ Tkinter: Available (built-in)\n"
        status_info += f"{'✓' if PANDAS_AVAILABLE else '✗'} Pandas: {'Available' if PANDAS_AVAILABLE else 'Not Available'}\n"
        status_info += f"{'✓' if PIL_AVAILABLE else '✗'} PIL/Pillow: {'Available' if PIL_AVAILABLE else 'Not Available'}\n"
        status_info += f"{'✓' if MATPLOTLIB_AVAILABLE else '✗'} Matplotlib: {'Available' if MATPLOTLIB_AVAILABLE else 'Not Available'}\n"
        status_info += f"{'✓' if NUMPY_AVAILABLE else '✗'} NumPy: {'Available' if NUMPY_AVAILABLE else 'Not Available'}\n"
        status_info += f"\nThermal Pipeline: {'Available' if os.path.exists('thermal_pipeline_hottest.py') else 'Not Found'}\n"
        
        self.status_text.delete(1.0, tk.END)
        self.status_text.insert(tk.END, status_info)
        
    def select_csv_file(self):
        file_path = filedialog.askopenfilename(
            title="Select CSV File for Thermal Analysis",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if file_path:
            self.csv_file_path = file_path
            filename = os.path.basename(file_path)
            self.csv_file_label.config(text=filename, foreground="black")
            self.log_message(f"Selected CSV file: {file_path}")
            
    def select_results_folder(self):
        folder = filedialog.askdirectory(title="Select Results Folder")
        if folder:
            self.current_folder = folder
            self.folder_label.config(text=os.path.basename(folder))
            self.load_results()
            
    def process_csv_file(self):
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
        self.progress_label.config(text="Processing...")
        
        self.processing_thread = threading.Thread(target=self.run_thermal_pipeline, daemon=True)
        self.processing_thread.start()
        
    def run_thermal_pipeline(self):
        try:
            cmd = [
                sys.executable, "thermal_pipeline_hottest.py",
                self.csv_file_path,
                "--outdir", self.temp_output_dir,
                "--gaussian-sigma", self.sigma_var.get(),
                "--grad-pctl", self.grad_var.get(),
                "--region-min-area", self.area_var.get(),
                "--image-dpi", "100"
            ]
            
            self.log_message(f"Running command: {' '.join(cmd)}")
            
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=os.getcwd())
            self.root.after(0, self.pipeline_finished, result)
            
        except Exception as e:
            self.root.after(0, self.pipeline_error, str(e))
            
    def pipeline_finished(self, result):
        self.is_processing = False
        self.progress_bar.stop()
        
        if result.returncode == 0:
            self.progress_label.config(text="Completed!")
            self.log_message("Thermal pipeline completed successfully!")
            self.log_message("Output:")
            self.log_message(result.stdout)
            
            # Load results
            self.current_folder = self.temp_output_dir
            self.folder_label.config(text=os.path.basename(self.temp_output_dir))
            self.load_results()
            
            messagebox.showinfo("Success", "Thermal analysis completed successfully!")
            
        else:
            self.progress_label.config(text="Failed")
            self.log_message("Thermal pipeline failed!")
            self.log_message("Error output:")
            self.log_message(result.stderr)
            messagebox.showerror("Error", f"Pipeline failed:\n{result.stderr}")
            
    def pipeline_error(self, error_msg):
        self.is_processing = False
        self.progress_bar.stop()
        self.progress_label.config(text="Error")
        self.log_message(f"Error: {error_msg}")
        messagebox.showerror("Error", f"Processing error: {error_msg}")
        
    def log_message(self, message):
        """Add a message to the log tab"""
        self.log_text.insert(tk.END, f"{message}\n")
        self.log_text.see(tk.END)
        
    def load_results(self):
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
            self.log_message(f"Error reading directory: {e}")
            return
        
        # Load CSV data
        csv_path = os.path.join(self.current_folder, "hotspot_stats.csv")
        if os.path.exists(csv_path) and PANDAS_AVAILABLE:
            try:
                self.csv_data = pd.read_csv(csv_path)
                self.populate_csv_tree()
                self.log_message(f"Loaded hotspot data: {len(self.csv_data)} hotspots found")
            except Exception as e:
                self.log_message(f"Could not load CSV: {e}")
                self.csv_data = None
        else:
            self.csv_data = None
            if not PANDAS_AVAILABLE:
                self.log_message("Pandas not available - CSV viewing disabled")
            
        # Populate file list
        self.files_listbox.delete(0, tk.END)
        try:
            for file in os.listdir(self.current_folder):
                self.files_listbox.insert(tk.END, file)
        except Exception as e:
            self.log_message(f"Error reading files: {e}")
            
        # Display first image
        if self.image_files and PIL_AVAILABLE:
            self.current_image_index = 0
            self.display_current_image()
        else:
            self.image_label.config(text="0/0" if not PIL_AVAILABLE else "0/0")
            if not PIL_AVAILABLE:
                self.log_message("PIL not available - image viewing disabled")
            
    def populate_csv_tree(self):
        if self.csv_data is None or not PANDAS_AVAILABLE:
            return
            
        # Clear existing items
        for item in self.csv_tree.get_children():
            self.csv_tree.delete(item)
            
        # Configure columns
        columns = list(self.csv_data.columns)
        self.csv_tree['columns'] = columns
        self.csv_tree['show'] = 'headings'
        
        # Set column headings and widths
        for col in columns:
            self.csv_tree.heading(col, text=col)
            self.csv_tree.column(col, width=80, minwidth=50)
            
        # Insert data
        for index, row in self.csv_data.iterrows():
            values = [str(row[col]) for col in columns]
            self.csv_tree.insert('', 'end', values=values)
            
    def display_current_image(self):
        if not self.image_files or self.current_image_index >= len(self.image_files) or not PIL_AVAILABLE:
            return
            
        image_file = self.image_files[self.current_image_index]
        image_path = os.path.join(self.current_folder, image_file)
        
        try:
            # Load and display image
            img = Image.open(image_path)
            
            # Calculate display size (max 250x150 while maintaining aspect ratio)
            max_width, max_height = 250, 150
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
            
            # Update image label
            self.image_label.config(text=f"{self.current_image_index + 1}/{len(self.image_files)}")
            
        except Exception as e:
            self.log_message(f"Could not load image {image_file}: {e}")
            
    def prev_image(self):
        if self.image_files and self.current_image_index > 0:
            self.current_image_index -= 1
            self.display_current_image()
            
    def next_image(self):
        if self.image_files and self.current_image_index < len(self.image_files) - 1:
            self.current_image_index += 1
            self.display_current_image()
            
    def on_file_select(self, event):
        selection = self.files_listbox.curselection()
        if selection:
            selected_file = self.files_listbox.get(selection[0])
            if selected_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                try:
                    self.current_image_index = self.image_files.index(selected_file)
                    self.display_current_image()
                except ValueError:
                    pass

def main():
    try:
        root = tk.Tk()
        app = RobustThermalViewer(root)
        root.mainloop()
    except Exception as e:
        print(f"Error starting application: {e}")
        input("Press Enter to exit...")

if __name__ == "__main__":
    main()
