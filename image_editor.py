#!/usr/bin/env python3
"""
Image Editor & Batch Converter (JPG + PNG)
A desktop GUI tool built with Tkinter + Pillow + NumPy (+ optional tkinterdnd2 for drag & drop).

Features:
- Drag & drop images (or multi-select button)
- Load & edit both JPG and PNG files
- Resize (exact or maintain aspect ratio)
- Horizontal mirror (flip left-right)
- Rotate in 90-degree increments
- Make background transparent (color key with tolerance) — works on JPGs (converts to PNG) and existing PNGs
- Live preview of edits on selected/first image (side-by-side original vs edited)
- Batch process all loaded images with same settings
- Choose output folder, saves as .png (avoids overwrites with _1, _2 suffix)

Requirements (user side):
    pip install pillow numpy
    # For drag & drop (recommended on Windows):
    pip install tkinterdnd2

Run:
    python image_editor.py

Author: Grok (built for Stephen Thomas)
"""

import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, colorchooser
from PIL import Image, ImageTk, ImageOps
import numpy as np
from pathlib import Path
import sys

# Optional drag & drop support (pip install tkinterdnd2)
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    DND_AVAILABLE = True
except ImportError:
    DND_AVAILABLE = False

class JPGtoPNGEditor:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Editor & Batch Converter (JPG + PNG) — Drag & Drop Supported")
        self.root.geometry("980x720")
        self.root.minsize(900, 650)
        
        # State
        self.image_paths = []          # Full paths of loaded images
        self.rotation = 0              # Current rotation in degrees (0, 90, 180, 270)
        self.bg_color = (255, 255, 255)  # RGB background color to remove
        self.preview_images = {}       # Keep PhotoImage refs alive
        
        # Tkinter Variables
        self.mirror_var = tk.BooleanVar(value=False)
        self.make_transparent_var = tk.BooleanVar(value=True)
        self.resize_w_var = tk.StringVar(value="")
        self.resize_h_var = tk.StringVar(value="")
        self.tolerance_var = tk.IntVar(value=25)
        self.status_var = tk.StringVar(value="Ready. Load JPG images to begin.")
        self.output_dir_var = tk.StringVar(value="")
        
        self._setup_styles()
        self._build_ui()
        
        # Center window
        self.root.update_idletasks()
        x = (self.root.winfo_screenwidth() // 2) - (self.root.winfo_width() // 2)
        y = (self.root.winfo_screenheight() // 2) - (self.root.winfo_height() // 2)
        self.root.geometry(f"+{x}+{y}")

    def _setup_styles(self):
        style = ttk.Style()
        try:
            style.theme_use('clam')  # or 'vista' on Windows
        except:
            pass
        style.configure('TButton', padding=6)
        style.configure('Accent.TButton', font=('Segoe UI', 10, 'bold'))
        style.configure('Title.TLabel', font=('Segoe UI', 14, 'bold'))
        style.configure('Header.TLabel', font=('Segoe UI', 11, 'bold'))

    def _build_ui(self):
        # ========== TOP BAR ==========
        top_frame = ttk.Frame(self.root, padding=(10, 8))
        top_frame.pack(fill=tk.X)
        
        ttk.Label(top_frame, text="JPG → Transparent PNG Editor", style='Title.TLabel').pack(side=tk.LEFT)
        
        ttk.Button(top_frame, text="📂 Load JPG/PNG Images (Multi-select)", 
                   command=self.load_images, style='Accent.TButton').pack(side=tk.RIGHT, padx=5)
        ttk.Button(top_frame, text="🗑 Clear All", 
                   command=self.clear_images).pack(side=tk.RIGHT, padx=5)

        # ========== MAIN CONTENT (3 columns) ==========
        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        # ---- LEFT: Image List ----
        list_frame = ttk.LabelFrame(main_pane, text="Loaded Images — Drag & Drop here too (JPG/PNG)", padding=8)
        main_pane.add(list_frame, weight=1)
        
        list_inner = ttk.Frame(list_frame)
        list_inner.pack(fill=tk.BOTH, expand=True)
        
        self.listbox = tk.Listbox(list_inner, selectmode=tk.EXTENDED, height=12,
                                  font=('Consolas', 9), activestyle='dotbox')
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.listbox.bind('<<ListboxSelect>>', self.on_list_select)
        
        # Drag & drop support (if tkinterdnd2 is available)
        if DND_AVAILABLE:
            try:
                self.listbox.drop_target_register(DND_FILES)
                self.listbox.dnd_bind('<<Drop>>', self.on_file_drop)
            except Exception:
                pass  # silently ignore if registration fails
        
        scrollbar = ttk.Scrollbar(list_inner, orient=tk.VERTICAL, command=self.listbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.listbox.config(yscrollcommand=scrollbar.set)
        
        btns = ttk.Frame(list_frame)
        btns.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(btns, text="Remove Selected", command=self.remove_selected).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(btns, text="Clear List", command=self.clear_images).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4,0))

        # ---- MIDDLE: Settings ----
        settings_frame = ttk.LabelFrame(main_pane, text="Edit Settings (applied to ALL images)", padding=10)
        main_pane.add(settings_frame, weight=2)

        # Resize
        res_frame = ttk.LabelFrame(settings_frame, text="Resize (optional)", padding=8)
        res_frame.pack(fill=tk.X, pady=(0, 8))
        
        ttk.Label(res_frame, text="Width (px):").grid(row=0, column=0, sticky=tk.W, padx=4)
        self.w_entry = ttk.Entry(res_frame, textvariable=self.resize_w_var, width=8)
        self.w_entry.grid(row=0, column=1, padx=2)
        
        ttk.Label(res_frame, text="×  Height (px):").grid(row=0, column=2, sticky=tk.W, padx=4)
        self.h_entry = ttk.Entry(res_frame, textvariable=self.resize_h_var, width=8)
        self.h_entry.grid(row=0, column=3, padx=2)
        
        ttk.Label(res_frame, text="(Leave blank = keep original. Both = stretch. One = maintain aspect ratio)", 
                  font=('Segoe UI', 8), foreground='#666').grid(row=1, column=0, columnspan=4, sticky=tk.W, pady=(4,0))

        # Mirror & Rotate
        trans_frame = ttk.LabelFrame(settings_frame, text="Transform", padding=8)
        trans_frame.pack(fill=tk.X, pady=(0, 8))
        
        self.mirror_check = ttk.Checkbutton(trans_frame, text="Mirror Horizontally (flip left ↔ right)", 
                                            variable=self.mirror_var)
        self.mirror_check.pack(anchor=tk.W, pady=2)
        
        rot_frame = ttk.Frame(trans_frame)
        rot_frame.pack(fill=tk.X, pady=4)
        ttk.Label(rot_frame, text="Rotation:").pack(side=tk.LEFT)
        self.rot_label = ttk.Label(rot_frame, text="0°", width=6, font=('Segoe UI', 10, 'bold'))
        self.rot_label.pack(side=tk.LEFT, padx=6)
        
        ttk.Button(rot_frame, text="↺ -90°", command=lambda: self.change_rotation(-90)).pack(side=tk.LEFT, padx=2)
        ttk.Button(rot_frame, text="+90° ↻", command=lambda: self.change_rotation(90)).pack(side=tk.LEFT, padx=2)
        ttk.Button(rot_frame, text="Reset", command=self.reset_rotation).pack(side=tk.LEFT, padx=6)

        # Transparent Background
        bg_frame = ttk.LabelFrame(settings_frame, text="Background to Transparent (PNG)", padding=8)
        bg_frame.pack(fill=tk.X, pady=(0, 8))
        
        self.trans_check = ttk.Checkbutton(bg_frame, text="Make background transparent (color key → PNG with alpha)", 
                                           variable=self.make_transparent_var)
        self.trans_check.pack(anchor=tk.W)
        
        color_row = ttk.Frame(bg_frame)
        color_row.pack(fill=tk.X, pady=4)
        
        ttk.Label(color_row, text="Background color:").pack(side=tk.LEFT)
        self.color_canvas = tk.Canvas(color_row, width=28, height=22, bg='#FFFFFF', 
                                      highlightthickness=1, highlightbackground='#333')
        self.color_canvas.pack(side=tk.LEFT, padx=6)
        self.color_canvas.bind("<Button-1>", lambda e: self.choose_bg_color())
        
        self.color_label = ttk.Label(color_row, text="RGB: (255, 255, 255)")
        self.color_label.pack(side=tk.LEFT, padx=4)
        
        ttk.Button(color_row, text="Pick Color", command=self.choose_bg_color).pack(side=tk.LEFT, padx=6)
        
        tol_frame = ttk.Frame(bg_frame)
        tol_frame.pack(fill=tk.X, pady=2)
        ttk.Label(tol_frame, text="Tolerance (0-100):").pack(side=tk.LEFT)
        self.tol_scale = ttk.Scale(tol_frame, from_=0, to=100, variable=self.tolerance_var, 
                                   orient=tk.HORIZONTAL, length=180, command=self._on_tolerance_change)
        self.tol_scale.pack(side=tk.LEFT, padx=6)
        self.tol_value_label = ttk.Label(tol_frame, text="25", width=4)
        self.tol_value_label.pack(side=tk.LEFT)
        ttk.Label(tol_frame, text="(higher = more pixels become transparent)", 
                  font=('Segoe UI', 8), foreground='#666').pack(side=tk.LEFT, padx=8)

        # Preview button
        preview_frame = ttk.Frame(settings_frame)
        preview_frame.pack(fill=tk.X, pady=6)
        ttk.Button(preview_frame, text="👁 Preview Changes on Selected / First Image (JPG or PNG)", 
                   command=self.show_preview, style='Accent.TButton').pack(fill=tk.X, ipady=4)

        # ---- RIGHT: Output & Actions ----
        action_frame = ttk.LabelFrame(main_pane, text="Output & Actions", padding=10)
        main_pane.add(action_frame, weight=1)

        ttk.Label(action_frame, text="Output Folder:", style='Header.TLabel').pack(anchor=tk.W)
        
        out_row = ttk.Frame(action_frame)
        out_row.pack(fill=tk.X, pady=4)
        self.output_label = ttk.Label(out_row, text="(not selected)", foreground='#888', wraplength=220)
        self.output_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        ttk.Button(action_frame, text="📁 Choose Output Folder", 
                   command=self.choose_output_dir).pack(fill=tk.X, pady=2)
        
        ttk.Separator(action_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=8)
        
        # Progress
        self.progress = ttk.Progressbar(action_frame, mode='determinate', length=200)
        self.progress.pack(fill=tk.X, pady=4)
        
        self.convert_btn = ttk.Button(action_frame, text="🚀 CONVERT & SAVE ALL AS PNG", 
                                      command=self.save_all, style='Accent.TButton')
        self.convert_btn.pack(fill=tk.X, ipady=8, pady=6)
        
        ttk.Label(action_frame, text="All loaded images (JPG or PNG) will be processed with the current settings above.\n\n"
                                     "• JPGs are converted to PNG\n"
                                     "• PNGs stay as PNG (transparency preserved or updated)\n"
                                     "• Resize / Mirror / Rotate applied\n"
                                     "• Transparent background color-key (if enabled)\n"
                                     "• Files named: originalname.png (or _1.png if exists)",
                  font=('Segoe UI', 8), foreground='#555', justify=tk.LEFT, wraplength=240).pack(anchor=tk.W, pady=6)

        # ========== STATUS BAR ==========
        status_bar = ttk.Frame(self.root, relief=tk.SUNKEN, padding=(6, 3))
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)
        ttk.Label(status_bar, textvariable=self.status_var, font=('Segoe UI', 9)).pack(side=tk.LEFT)
        ttk.Label(status_bar, text="  |  Tip: Drag & drop JPG/PNG files or select in list for targeted preview", 
                  font=('Segoe UI', 8), foreground='#666').pack(side=tk.RIGHT)

        # Initial color swatch
        self.update_color_swatch()
        self.tol_value_label.config(text=str(self.tolerance_var.get()))

    def _on_tolerance_change(self, val):
        self.tol_value_label.config(text=str(int(float(val))))

    def update_color_swatch(self):
        hex_col = '#%02x%02x%02x' % self.bg_color
        self.color_canvas.config(bg=hex_col)
        self.color_label.config(text=f"RGB: {self.bg_color}")

    def choose_bg_color(self):
        initial = '#%02x%02x%02x' % self.bg_color
        rgb, hexval = colorchooser.askcolor(initialcolor=initial, title="Choose color to make transparent")
        if rgb:
            self.bg_color = tuple(int(c) for c in rgb)
            self.update_color_swatch()

    def change_rotation(self, delta):
        self.rotation = (self.rotation + delta) % 360
        self.rot_label.config(text=f"{self.rotation}°")

    def reset_rotation(self):
        self.rotation = 0
        self.rot_label.config(text="0°")

    def load_images(self):
        files = filedialog.askopenfilenames(
            title="Select one or more JPG or PNG images",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png"),
                ("JPEG Images", "*.jpg *.jpeg"),
                ("PNG Images", "*.png"),
                ("All Files", "*.*")
            ]
        )
        if not files:
            return
        
        added = 0
        for f in files:
            f_lower = f.lower()
            if f_lower.endswith(('.jpg', '.jpeg', '.png')) and f not in self.image_paths:
                self.image_paths.append(f)
                self.listbox.insert(tk.END, os.path.basename(f))
                added += 1
        
        if added:
            self.status_var.set(f"{len(self.image_paths)} images loaded  ({added} new)")
        else:
            self.status_var.set(f"{len(self.image_paths)} images loaded (no new images added)")

    def on_file_drop(self, event):
        """Handle files dropped onto the listbox (requires tkinterdnd2)."""
        try:
            # event.data can be a string with multiple paths (sometimes brace-wrapped on Windows)
            if hasattr(self.root, 'splitlist'):
                files = self.root.splitlist(event.data)
            else:
                files = str(event.data).split()
            
            added = 0
            for f in files:
                f = f.strip('{}').strip('"').strip("'")  # clean common wrappers
                if not f:
                    continue
                f_lower = f.lower()
                if f_lower.endswith(('.jpg', '.jpeg', '.png')) and f not in self.image_paths:
                    self.image_paths.append(f)
                    self.listbox.insert(tk.END, os.path.basename(f))
                    added += 1
            
            if added:
                self.status_var.set(f"{len(self.image_paths)} images loaded ({added} added via drag & drop)")
            elif files:
                self.status_var.set(f"{len(self.image_paths)} images loaded (no new supported files dropped)")
        except Exception as e:
            messagebox.showwarning("Drag & Drop Error", f"Could not process dropped files:\n{e}")

    def remove_selected(self):
        selected = self.listbox.curselection()
        if not selected:
            return
        # Remove from end to start to keep indices valid
        for idx in reversed(selected):
            self.listbox.delete(idx)
            del self.image_paths[idx]
        self.status_var.set(f"{len(self.image_paths)} images loaded")

    def clear_images(self):
        if not self.image_paths:
            return
        if messagebox.askyesno("Clear List", "Remove all images from the list?"):
            self.listbox.delete(0, tk.END)
            self.image_paths.clear()
            self.status_var.set("Ready. Load JPG images to begin.")

    def on_list_select(self, event=None):
        # Could auto-preview here, but user clicks Preview button instead
        pass

    def get_target_size(self, orig_w, orig_h):
        """Calculate target size based on entries. Returns (w, h) or (orig_w, orig_h)"""
        w_str = self.resize_w_var.get().strip()
        h_str = self.resize_h_var.get().strip()
        
        try:
            tw = int(w_str) if w_str else 0
            th = int(h_str) if h_str else 0
        except ValueError:
            return orig_w, orig_h
        
        if tw <= 0 and th <= 0:
            return orig_w, orig_h
        if tw > 0 and th > 0:
            return tw, th  # exact stretch
        if tw > 0:
            ratio = tw / float(orig_w)
            return tw, max(1, int(orig_h * ratio))
        if th > 0:
            ratio = th / float(orig_h)
            return max(1, int(orig_w * ratio)), th
        return orig_w, orig_h

    def make_background_transparent(self, img, bg_rgb, tolerance):
        """Use numpy for fast color keying to alpha=0"""
        if img.mode != 'RGBA':
            img = img.convert('RGBA')
        arr = np.array(img, dtype=np.float32)  # (H, W, 4)
        rgb = arr[:, :, :3]
        dist = np.sqrt(np.sum((rgb - np.array(bg_rgb, dtype=np.float32))**2, axis=2))
        mask = dist <= tolerance
        arr[mask, 3] = 0.0
        return Image.fromarray(arr.astype(np.uint8), mode='RGBA')

    def process_image(self, img_path):
        """Core processing pipeline. Returns PIL Image or None on error."""
        try:
            with Image.open(img_path) as im:
                # Preserve EXIF orientation if present
                try:
                    im = ImageOps.exif_transpose(im)
                except Exception:
                    pass  # ImageOps may not be imported, fallback ok
                
                im = im.convert('RGBA')
                
                # 1. Mirror
                if self.mirror_var.get():
                    im = im.transpose(Image.FLIP_LEFT_RIGHT)
                
                # 2. Rotate (positive = CCW). Expand to keep all content.
                rot = self.rotation % 360
                if rot != 0:
                    fillcolor = (0, 0, 0, 0) if self.make_transparent_var.get() else (255, 255, 255, 255)
                    im = im.rotate(-rot, expand=True, fillcolor=fillcolor)  # -rot for intuitive CW feel on +90 button? Adjust as needed.
                
                # 3. Resize
                orig_w, orig_h = im.size
                new_w, new_h = self.get_target_size(orig_w, orig_h)
                if (new_w, new_h) != (orig_w, orig_h):
                    im = im.resize((new_w, new_h), Image.LANCZOS)
                
                # 4. Transparent background (color key)
                if self.make_transparent_var.get():
                    im = self.make_background_transparent(im, self.bg_color, self.tolerance_var.get())
                else:
                    # Composite on white to remove any alpha from rotation
                    if im.mode == 'RGBA':
                        bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
                        im = Image.alpha_composite(bg, im).convert('RGB')
                
                return im
        except Exception as e:
            print(f"Error processing {img_path}: {e}", file=sys.stderr)
            return None

    def show_preview(self):
        if not self.image_paths:
            messagebox.showwarning("No Images", "Please load at least one JPG image first.")
            return
        
        # Determine which image to preview
        sel = self.listbox.curselection()
        if sel:
            idx = sel[0]
            path = self.image_paths[idx]
        else:
            path = self.image_paths[0]
            idx = 0
        
        processed = self.process_image(path)
        if processed is None:
            messagebox.showerror("Processing Error", f"Could not process image:\n{os.path.basename(path)}")
            return
        
        # Create preview window
        win = tk.Toplevel(self.root)
        win.title(f"Preview • {os.path.basename(path)}")
        win.geometry("920x520")
        win.transient(self.root)
        
        try:
            orig = Image.open(path)
            try:
                orig = ImageOps.exif_transpose(orig)
            except:
                pass
            orig = orig.convert('RGBA')
            
            # Fit both images to preview box
            MAX = 420
            def fit(img):
                w, h = img.size
                scale = min(MAX / w, MAX / h, 1.0)
                if scale < 1.0:
                    return img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
                return img.copy()
            
            orig_fit = fit(orig)
            proc_fit = fit(processed)
            
            # PhotoImages - store to prevent GC
            self.preview_images['orig'] = ImageTk.PhotoImage(orig_fit)
            self.preview_images['proc'] = ImageTk.PhotoImage(proc_fit)
            
            container = ttk.Frame(win, padding=10)
            container.pack(fill=tk.BOTH, expand=True)
            
            # Original side
            left = ttk.LabelFrame(container, text=f"Original  •  {orig.size[0]}×{orig.size[1]} px")
            left.pack(side=tk.LEFT, padx=8, pady=4, fill=tk.BOTH, expand=True)
            ttk.Label(left, image=self.preview_images['orig']).pack(padx=6, pady=6)
            
            # Edited side
            right = ttk.LabelFrame(container, text=f"Edited Preview  •  {processed.size[0]}×{processed.size[1]} px")
            right.pack(side=tk.LEFT, padx=8, pady=4, fill=tk.BOTH, expand=True)
            ttk.Label(right, image=self.preview_images['proc']).pack(padx=6, pady=6)
            
            # Info footer
            info = ttk.Frame(container)
            info.pack(fill=tk.X, pady=(8, 0))
            trans_text = "Transparent background ENABLED" if self.make_transparent_var.get() else "No transparency (solid background)"
            ttk.Label(info, text=f"Settings: Mirror={self.mirror_var.get()}  |  Rotation={self.rotation}°  |  {trans_text}", 
                      font=('Segoe UI', 9)).pack()
            
            ttk.Button(win, text="Close Preview Window", command=win.destroy).pack(pady=8)
            
        except Exception as e:
            win.destroy()
            messagebox.showerror("Preview Failed", str(e))

    def choose_output_dir(self):
        directory = filedialog.askdirectory(title="Choose folder to save converted PNG files")
        if directory:
            self.output_dir_var.set(directory)
            self.output_label.config(text=directory, foreground='#006400')

    def save_all(self):
        if not self.image_paths:
            messagebox.showwarning("No Images", "Load some JPG images first.")
            return
        
        out_dir = self.output_dir_var.get().strip()
        if not out_dir:
            messagebox.showwarning("Output Folder Required", 
                                   "Please choose an output folder before converting.")
            return
        
        if not os.path.isdir(out_dir):
            try:
                os.makedirs(out_dir, exist_ok=True)
            except Exception as e:
                messagebox.showerror("Folder Error", f"Could not create output folder:\n{e}")
                return
        
        total = len(self.image_paths)
        self.progress['maximum'] = total
        self.progress['value'] = 0
        self.convert_btn.config(state=tk.DISABLED)
        self.status_var.set("Processing images...")
        self.root.update_idletasks()
        
        success_count = 0
        failed = []
        
        for i, path in enumerate(self.image_paths):
            base_name = Path(path).stem
            out_path = os.path.join(out_dir, f"{base_name}.png")
            
            # Make unique filename if exists
            counter = 1
            original_out = out_path
            while os.path.exists(out_path):
                out_path = os.path.join(out_dir, f"{base_name}_{counter}.png")
                counter += 1
            
            processed = self.process_image(path)
            if processed:
                try:
                    processed.save(out_path, format='PNG', optimize=True)
                    success_count += 1
                except Exception as e:
                    failed.append(f"{os.path.basename(path)} (save error: {e})")
            else:
                failed.append(os.path.basename(path))
            
            self.progress['value'] = i + 1
            self.status_var.set(f"Processing {i+1} of {total}...")
            self.root.update_idletasks()
        
        # Reset UI
        self.progress['value'] = 0
        self.convert_btn.config(state=tk.NORMAL)
        
        # Report
        if success_count == total:
            msg = f"✅ Success! All {total} images converted and saved to:\n{out_dir}"
            # Note: unique naming with _N suffix happens automatically if filename conflict
            messagebox.showinfo("Batch Conversion Complete", msg)
        else:
            msg = f"Converted {success_count} of {total} images.\n\nFailed files:\n" + "\n".join(failed[:8])
            if len(failed) > 8:
                msg += f"\n... and {len(failed)-8} more."
            messagebox.showwarning("Partial Success", msg)
        
        self.status_var.set(f"Done. {success_count}/{total} PNG files saved to output folder.")

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    # Check dependencies
    try:
        import PIL
        import numpy
    except ImportError as e:
        print("Missing required package. Please run:")
        print("    pip install pillow numpy")
        sys.exit(1)
    
    if DND_AVAILABLE:
        root = TkinterDnD.Tk()
    else:
        root = tk.Tk()
        print("Note: tkinterdnd2 not found — drag & drop is disabled.")
        print("      Install with: pip install tkinterdnd2   (for best Windows experience)")
    
    app = JPGtoPNGEditor(root)
    app.run()
