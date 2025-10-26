#!/usr/bin/env python3
"""
Beautiful Thermal Pipeline Results Viewer with CSV Upload
--------------------------------------------------------
A modern, beautiful GUI application with enhanced UI/UX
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

class BeautifulThermalViewer:
    def __init__(self, root):
        self.root = root
        self.root.title("🔥 Thermal Analysis Pro")
        self.root.geometry("1300x850")
        self.root.minsize(1100, 700)
        
        # Configure modern styling
        self.setup_styles()
        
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
        
    def setup_styles(self):
        """Configure modern styling"""
        style = ttk.Style()
        
        # Configure modern theme
        style.theme_use('clam')
        
        # Define color scheme
        colors = {
            'primary': '#2E86AB',      # Blue
            'secondary': '#A23B72',     # Pink
            'accent': '#F18F01',       # Orange
            'success': '#C73E1D',      # Red
            'background': '#F8F9FA',   # Light gray
            'surface': '#FFFFFF',      # White
            'text': '#2C3E50',         # Dark blue-gray
            'text_light': '#6C757D'    # Light gray
        }
        
        # Configure styles
        style.configure('Title.TLabel', 
                       font=('Segoe UI', 24, 'bold'),
                       foreground=colors['primary'],
                       background=colors['background'])
        
        style.configure('Subtitle.TLabel',
                       font=('Segoe UI', 12, 'bold'),
                       foreground=colors['text'],
                       background=colors['background'])
        
        style.configure('Modern.TButton',
                       font=('Segoe UI', 10, 'bold'),
                       padding=(15, 8))
        
        style.configure('Primary.TButton',
                       font=('Segoe UI', 10, 'bold'),
                       padding=(15, 8))
        
        style.configure('Success.TButton',
                       font=('Segoe UI', 10, 'bold'),
                       padding=(15, 8))
        
        style.configure('Modern.TFrame',
                       background=colors['background'])
        
        style.configure('Card.TFrame',
                       background=colors['surface'],
                       relief='solid',
                       borderwidth=1)
        
        # Configure notebook style
        style.configure('Modern.TNotebook',
                       background=colors['background'],
                       borderwidth=0)
        
        style.configure('Modern.TNotebook.Tab',
                       padding=(20, 10),
                       font=('Segoe UI', 10, 'bold'))
        
        # Store colors for later use
        self.colors = colors
        
    def create_widgets(self):
        # Main container with padding
        main_container = ttk.Frame(self.root, style='Modern.TFrame')
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Header section
        self.create_header(main_container)
        
        # Main content area
        content_frame = ttk.Frame(main_container, style='Modern.TFrame')
        content_frame.pack(fill=tk.BOTH, expand=True, pady=(20, 0))
        
        # Left panel - Controls
        self.create_control_panel(content_frame)
        
        # Right panel - Results
        self.create_results_panel(content_frame)
        
    def create_header(self, parent):
        """Create beautiful header section"""
        header_frame = ttk.Frame(parent, style='Modern.TFrame')
        header_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Title
        title_label = ttk.Label(header_frame, 
                              text="🔥 Thermal Analysis Pro", 
                              style='Title.TLabel')
        title_label.pack(side=tk.LEFT)
        
        # Status indicator
        self.status_frame = ttk.Frame(header_frame, style='Modern.TFrame')
        self.status_frame.pack(side=tk.RIGHT)
        
        self.status_indicator = tk.Canvas(self.status_frame, width=20, height=20, 
                                        bg=self.colors['background'], highlightthickness=0)
        self.status_indicator.pack(side=tk.LEFT, padx=(0, 10))
        self.status_indicator.create_oval(2, 2, 18, 18, fill=self.colors['success'], outline="")
        
        self.status_label = ttk.Label(self.status_frame, text="Ready", 
                                     style='Subtitle.TLabel')
        self.status_label.pack(side=tk.LEFT)
        
    def create_control_panel(self, parent):
        """Create beautiful control panel"""
        control_frame = ttk.Frame(parent, style='Card.TFrame')
        control_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 15))
        
        # Control header
        control_header = ttk.Frame(control_frame, style='Card.TFrame')
        control_header.pack(fill=tk.X, padx=20, pady=(20, 10))
        
        ttk.Label(control_header, text="📁 File Operations", 
                 style='Subtitle.TLabel').pack(anchor=tk.W)
        
        # CSV Upload section
        upload_section = ttk.Frame(control_frame, style='Card.TFrame')
        upload_section.pack(fill=tk.X, padx=20, pady=(0, 15))
        
        # Upload button with icon
        upload_frame = ttk.Frame(upload_section, style='Card.TFrame')
        upload_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.upload_btn = ttk.Button(upload_frame, 
                                    text="📤 Select CSV File", 
                                    command=self.select_csv_file,
                                    style='Primary.TButton')
        self.upload_btn.pack(side=tk.LEFT, padx=(0, 15))
        
        self.csv_file_label = ttk.Label(upload_frame, 
                                       text="No file selected", 
                                       foreground=self.colors['text_light'],
                                       font=('Segoe UI', 9))
        self.csv_file_label.pack(side=tk.LEFT)
        
        # Process button
        self.process_btn = ttk.Button(upload_section, 
                                     text="🚀 Process Thermal Data", 
                                     command=self.process_csv_file,
                                     style='Success.TButton')
        self.process_btn.pack(fill=tk.X, pady=(0, 15))
        
        # Parameters section
        params_section = ttk.Frame(control_frame, style='Card.TFrame')
        params_section.pack(fill=tk.X, padx=20, pady=(0, 15))
        
        ttk.Label(params_section, text="⚙️ Analysis Parameters", 
                 style='Subtitle.TLabel').pack(anchor=tk.W, pady=(0, 10))
        
        # Parameter controls with modern styling
        self.create_parameter_controls(params_section)
        
        # Progress section
        progress_section = ttk.Frame(control_frame, style='Card.TFrame')
        progress_section.pack(fill=tk.X, padx=20, pady=(0, 20))
        
        ttk.Label(progress_section, text="📊 Processing Status", 
                 style='Subtitle.TLabel').pack(anchor=tk.W, pady=(0, 10))
        
        # Modern progress bar
        self.progress_frame = ttk.Frame(progress_section, style='Card.TFrame')
        self.progress_frame.pack(fill=tk.X)
        
        self.progress_label = ttk.Label(self.progress_frame, 
                                       text="Ready to process", 
                                       font=('Segoe UI', 9),
                                       foreground=self.colors['text_light'])
        self.progress_label.pack(anchor=tk.W, pady=(0, 5))
        
        self.progress_bar = ttk.Progressbar(self.progress_frame, 
                                           mode='indeterminate',
                                           length=300)
        self.progress_bar.pack(fill=tk.X)
        
    def create_parameter_controls(self, parent):
        """Create beautiful parameter controls"""
        # Gaussian sigma
        sigma_frame = ttk.Frame(parent, style='Card.TFrame')
        sigma_frame.pack(fill=tk.X, pady=(0, 8))
        
        ttk.Label(sigma_frame, text="Gaussian Sigma:", 
                 font=('Segoe UI', 9, 'bold')).pack(side=tk.LEFT)
        self.sigma_var = tk.StringVar(value="1.0")
        sigma_entry = ttk.Entry(sigma_frame, textvariable=self.sigma_var, width=8)
        sigma_entry.pack(side=tk.RIGHT)
        
        # Gradient percentile
        grad_frame = ttk.Frame(parent, style='Card.TFrame')
        grad_frame.pack(fill=tk.X, pady=(0, 8))
        
        ttk.Label(grad_frame, text="Gradient Threshold (%):", 
                 font=('Segoe UI', 9, 'bold')).pack(side=tk.LEFT)
        self.grad_var = tk.StringVar(value="97")
        grad_entry = ttk.Entry(grad_frame, textvariable=self.grad_var, width=8)
        grad_entry.pack(side=tk.RIGHT)
        
        # Region min area
        area_frame = ttk.Frame(parent, style='Card.TFrame')
        area_frame.pack(fill=tk.X, pady=(0, 8))
        
        ttk.Label(area_frame, text="Minimum Area (px):", 
                 font=('Segoe UI', 9, 'bold')).pack(side=tk.LEFT)
        self.area_var = tk.StringVar(value="50")
        area_entry = ttk.Entry(area_frame, textvariable=self.area_var, width=8)
        area_entry.pack(side=tk.RIGHT)
        
    def create_results_panel(self, parent):
        """Create beautiful results panel"""
        results_frame = ttk.Frame(parent, style='Card.TFrame')
        results_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Results header
        results_header = ttk.Frame(results_frame, style='Card.TFrame')
        results_header.pack(fill=tk.X, padx=20, pady=(20, 10))
        
        ttk.Label(results_header, text="📊 Analysis Results", 
                 style='Subtitle.TLabel').pack(side=tk.LEFT)
        
        # Navigation controls
        nav_frame = ttk.Frame(results_header, style='Card.TFrame')
        nav_frame.pack(side=tk.RIGHT)
        
        self.prev_btn = ttk.Button(nav_frame, text="◀", 
                                  command=self.prev_image,
                                  style='Modern.TButton',
                                  width=3)
        self.prev_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        self.image_label = ttk.Label(nav_frame, text="No images", 
                                    font=('Segoe UI', 9),
                                    foreground=self.colors['text_light'])
        self.image_label.pack(side=tk.LEFT, padx=5)
        
        self.next_btn = ttk.Button(nav_frame, text="▶", 
                                  command=self.next_image,
                                  style='Modern.TButton',
                                  width=3)
        self.next_btn.pack(side=tk.LEFT, padx=(5, 0))
        
        # Main results area
        results_content = ttk.Frame(results_frame, style='Card.TFrame')
        results_content.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 20))
        
        # Image display area
        self.image_frame = ttk.Frame(results_content, style='Card.TFrame')
        self.image_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 15))
        
        # Image canvas with modern styling
        self.image_canvas = tk.Canvas(self.image_frame, 
                                     bg=self.colors['surface'],
                                     highlightthickness=0,
                                     relief='flat')
        self.image_canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Scrollbars
        v_scrollbar = ttk.Scrollbar(self.image_frame, orient=tk.VERTICAL, 
                                   command=self.image_canvas.yview)
        h_scrollbar = ttk.Scrollbar(self.image_frame, orient=tk.HORIZONTAL, 
                                   command=self.image_canvas.xview)
        self.image_canvas.configure(yscrollcommand=v_scrollbar.set, 
                                   xscrollcommand=h_scrollbar.set)
        
        v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
        
        # Data panel
        self.create_data_panel(results_content)
        
    def create_data_panel(self, parent):
        """Create beautiful data panel"""
        data_frame = ttk.Frame(parent, width=320, style='Card.TFrame')
        data_frame.pack(side=tk.RIGHT, fill=tk.Y)
        data_frame.pack_propagate(False)
        
        # Modern notebook
        self.notebook = ttk.Notebook(data_frame, style='Modern.TNotebook')
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Hotspot stats tab
        self.create_hotspot_tab()
        
        # Files tab
        self.create_files_tab()
        
        # Log tab
        self.create_log_tab()
        
        # Status tab
        self.create_status_tab()
        
    def create_hotspot_tab(self):
        """Create beautiful hotspot stats tab"""
        self.csv_frame = ttk.Frame(self.notebook, style='Card.TFrame')
        self.notebook.add(self.csv_frame, text="🔥 Hotspots")
        
        # Header
        header_frame = ttk.Frame(self.csv_frame, style='Card.TFrame')
        header_frame.pack(fill=tk.X, padx=10, pady=(10, 5))
        
        ttk.Label(header_frame, text="Hotspot Statistics", 
                 font=('Segoe UI', 10, 'bold')).pack(anchor=tk.W)
        
        # Treeview with modern styling
        tree_frame = ttk.Frame(self.csv_frame, style='Card.TFrame')
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        
        self.csv_tree = ttk.Treeview(tree_frame, height=15)
        self.csv_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Scrollbar
        csv_scrollbar = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, 
                                    command=self.csv_tree.yview)
        csv_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.csv_tree.configure(yscrollcommand=csv_scrollbar.set)
        
    def create_files_tab(self):
        """Create beautiful files tab"""
        self.files_frame = ttk.Frame(self.notebook, style='Card.TFrame')
        self.notebook.add(self.files_frame, text="📁 Files")
        
        # Header
        header_frame = ttk.Frame(self.files_frame, style='Card.TFrame')
        header_frame.pack(fill=tk.X, padx=10, pady=(10, 5))
        
        ttk.Label(header_frame, text="Generated Files", 
                 font=('Segoe UI', 10, 'bold')).pack(anchor=tk.W)
        
        # File list
        list_frame = ttk.Frame(self.files_frame, style='Card.TFrame')
        list_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        
        self.files_listbox = tk.Listbox(list_frame, height=15,
                                       font=('Segoe UI', 9),
                                       selectbackground=self.colors['primary'],
                                       selectforeground='white')
        self.files_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.files_listbox.bind('<<ListboxSelect>>', self.on_file_select)
        
        # Scrollbar
        files_scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, 
                                      command=self.files_listbox.yview)
        files_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.files_listbox.configure(yscrollcommand=files_scrollbar.set)
        
    def create_log_tab(self):
        """Create beautiful log tab"""
        self.log_frame = ttk.Frame(self.notebook, style='Card.TFrame')
        self.notebook.add(self.log_frame, text="📝 Log")
        
        # Header
        header_frame = ttk.Frame(self.log_frame, style='Card.TFrame')
        header_frame.pack(fill=tk.X, padx=10, pady=(10, 5))
        
        ttk.Label(header_frame, text="Processing Log", 
                 font=('Segoe UI', 10, 'bold')).pack(anchor=tk.W)
        
        # Log text
        log_text_frame = ttk.Frame(self.log_frame, style='Card.TFrame')
        log_text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        
        self.log_text = tk.Text(log_text_frame, wrap=tk.WORD, height=15,
                               font=('Consolas', 9),
                               bg=self.colors['surface'],
                               fg=self.colors['text'])
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Scrollbar
        log_scrollbar = ttk.Scrollbar(log_text_frame, orient=tk.VERTICAL, 
                                    command=self.log_text.yview)
        log_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.configure(yscrollcommand=log_scrollbar.set)
        
    def create_status_tab(self):
        """Create beautiful status tab"""
        self.status_frame = ttk.Frame(self.notebook, style='Card.TFrame')
        self.notebook.add(self.status_frame, text="ℹ️ Status")
        
        # Header
        header_frame = ttk.Frame(self.status_frame, style='Card.TFrame')
        header_frame.pack(fill=tk.X, padx=10, pady=(10, 5))
        
        ttk.Label(header_frame, text="System Status", 
                 font=('Segoe UI', 10, 'bold')).pack(anchor=tk.W)
        
        # Status text
        status_text_frame = ttk.Frame(self.status_frame, style='Card.TFrame')
        status_text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        
        self.status_text = tk.Text(status_text_frame, wrap=tk.WORD, height=15,
                                  font=('Segoe UI', 9),
                                  bg=self.colors['surface'],
                                  fg=self.colors['text'])
        self.status_text.pack(fill=tk.BOTH, expand=True)
        
        # Initial status
        self.update_status()
        
    def update_status(self):
        """Update the status tab with dependency information"""
        status_info = "🔍 System Status Check\n" + "="*30 + "\n\n"
        status_info += f"✅ Tkinter: Available (built-in)\n"
        status_info += f"{'✅' if PANDAS_AVAILABLE else '❌'} Pandas: {'Available' if PANDAS_AVAILABLE else 'Not Available'}\n"
        status_info += f"{'✅' if PIL_AVAILABLE else '❌'} PIL/Pillow: {'Available' if PIL_AVAILABLE else 'Not Available'}\n"
        status_info += f"{'✅' if MATPLOTLIB_AVAILABLE else '❌'} Matplotlib: {'Available' if MATPLOTLIB_AVAILABLE else 'Not Available'}\n"
        status_info += f"{'✅' if NUMPY_AVAILABLE else '❌'} NumPy: {'Available' if NUMPY_AVAILABLE else 'Not Available'}\n"
        status_info += f"\n🔥 Thermal Pipeline: {'Available' if os.path.exists('thermal_pipeline_hottest.py') else 'Not Found'}\n"
        status_info += f"\n📁 Current Directory: {os.getcwd()}\n"
        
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
            self.csv_file_label.config(text=f"📄 {filename}", foreground=self.colors['text'])
            self.log_message(f"📁 Selected CSV file: {file_path}")
            self.update_status_indicator('ready')
            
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
        self.progress_label.config(text="🔄 Processing thermal data...")
        self.update_status_indicator('processing')
        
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
            
            self.log_message(f"🚀 Running command: {' '.join(cmd)}")
            
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=os.getcwd())
            self.root.after(0, self.pipeline_finished, result)
            
        except Exception as e:
            self.root.after(0, self.pipeline_error, str(e))
            
    def pipeline_finished(self, result):
        self.is_processing = False
        self.progress_bar.stop()
        
        if result.returncode == 0:
            self.progress_label.config(text="✅ Processing completed successfully!")
            self.log_message("🎉 Thermal pipeline completed successfully!")
            self.log_message("📊 Output:")
            self.log_message(result.stdout)
            
            # Load results
            self.current_folder = self.temp_output_dir
            self.load_results()
            self.update_status_indicator('success')
            
            messagebox.showinfo("Success", "🎉 Thermal analysis completed successfully!")
            
        else:
            self.progress_label.config(text="❌ Processing failed")
            self.log_message("❌ Thermal pipeline failed!")
            self.log_message("Error output:")
            self.log_message(result.stderr)
            self.update_status_indicator('error')
            messagebox.showerror("Error", f"Pipeline failed:\n{result.stderr}")
            
    def pipeline_error(self, error_msg):
        self.is_processing = False
        self.progress_bar.stop()
        self.progress_label.config(text="❌ Processing error")
        self.log_message(f"❌ Error: {error_msg}")
        self.update_status_indicator('error')
        messagebox.showerror("Error", f"Processing error: {error_msg}")
        
    def update_status_indicator(self, status):
        """Update the status indicator color"""
        self.status_indicator.delete("all")
        colors = {
            'ready': self.colors['success'],
            'processing': self.colors['accent'],
            'success': self.colors['success'],
            'error': self.colors['success']  # Red color
        }
        self.status_indicator.create_oval(2, 2, 18, 18, fill=colors.get(status, self.colors['success']), outline="")
        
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
            self.log_message(f"❌ Error reading directory: {e}")
            return
        
        # Load CSV data
        csv_path = os.path.join(self.current_folder, "hotspot_stats.csv")
        if os.path.exists(csv_path) and PANDAS_AVAILABLE:
            try:
                self.csv_data = pd.read_csv(csv_path)
                self.populate_csv_tree()
                self.log_message(f"📊 Loaded hotspot data: {len(self.csv_data)} hotspots found")
            except Exception as e:
                self.log_message(f"❌ Could not load CSV: {e}")
                self.csv_data = None
        else:
            self.csv_data = None
            if not PANDAS_AVAILABLE:
                self.log_message("⚠️ Pandas not available - CSV viewing disabled")
            
        # Populate file list
        self.files_listbox.delete(0, tk.END)
        try:
            for file in os.listdir(self.current_folder):
                self.files_listbox.insert(tk.END, file)
        except Exception as e:
            self.log_message(f"❌ Error reading files: {e}")
            
        # Display first image
        if self.image_files and PIL_AVAILABLE:
            self.current_image_index = 0
            self.display_current_image()
        else:
            self.image_label.config(text="No images found" if not PIL_AVAILABLE else "No images found")
            if not PIL_AVAILABLE:
                self.log_message("⚠️ PIL not available - image viewing disabled")
            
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
            
            # Calculate display size
            max_width, max_height = 800, 600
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
            self.image_label.config(text=f"Image {self.current_image_index + 1} of {len(self.image_files)}: {image_file}")
            
        except Exception as e:
            self.log_message(f"❌ Could not load image {image_file}: {e}")
            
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
        app = BeautifulThermalViewer(root)
        root.mainloop()
    except Exception as e:
        print(f"Error starting application: {e}")
        input("Press Enter to exit...")

if __name__ == "__main__":
    main()
