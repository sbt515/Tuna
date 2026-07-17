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
- Make background transparent (color key with tolerance) — works on JPGs (converts to PNG) and opaque images
- Pick key color from the selected image (eyedropper) or via system color dialog
- Already-transparent PNGs keep their alpha (color key is not re-applied)
- Outline-aware mode: only key color connected to the image outside becomes transparent; fills inside outlines stay solid
- Alpha recovery (dual plate): white-BG + black-BG versions → true per-pixel transparency
  (uses measured plate background colors, not assumed pure 255/0)
- Live preview of edits on selected/first image (side-by-side original vs edited)
- Parallel batch convert (multi-core) with live progress
- Faster PNG (default) or smaller optimized PNG toggle
- Choose output folder, saves as .png (avoids overwrites with _1, _2 suffix)
- Remembers last output folder between sessions

Requirements (user side):
    pip install pillow numpy
    # For drag & drop (recommended on Windows):
    pip install tkinterdnd2

Run:
    python image_editor.py

Author: Grok (built for Stephen Thomas)
"""

import json
import os
import sys
import threading
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from queue import Empty, Queue

import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, colorchooser
from PIL import Image, ImageTk, ImageOps

# Optional drag & drop support (pip install tkinterdnd2)
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    DND_AVAILABLE = True
except ImportError:
    DND_AVAILABLE = False

# Persisted UI preferences (last output folder, etc.)
SETTINGS_PATH = Path(__file__).resolve().parent / "tuna_settings.json"

# Cap workers so huge batches don't explode RAM (each worker holds full images).
_MAX_BATCH_WORKERS = 8


@dataclass(frozen=True)
class BatchSettings:
    """Picklable snapshot of edit options for worker processes."""
    mirror: bool
    make_transparent: bool
    protect_interior: bool
    bg_color: tuple  # (r, g, b)
    tolerance: int
    rotation: int
    resize_w: str
    resize_h: str
    fast_png: bool


def _target_size(orig_w, orig_h, w_str, h_str):
    """Calculate target size from width/height entry strings."""
    try:
        tw = int(w_str) if str(w_str).strip() else 0
        th = int(h_str) if str(h_str).strip() else 0
    except ValueError:
        return orig_w, orig_h

    if tw <= 0 and th <= 0:
        return orig_w, orig_h
    if tw > 0 and th > 0:
        return tw, th
    if tw > 0:
        ratio = tw / float(orig_w)
        return tw, max(1, int(orig_h * ratio))
    if th > 0:
        ratio = th / float(orig_h)
        return max(1, int(orig_w * ratio)), th
    return orig_w, orig_h


def _preview_resize_filter():
    """Faster filter for interactive previews (LANCZOS reserved for final export)."""
    try:
        return Image.Resampling.BILINEAR
    except AttributeError:
        return Image.BILINEAR


def process_image_core(img_path, settings: BatchSettings, max_work_edge=None):
    """Core processing pipeline (no Tk). Returns PIL Image or None on error.

    max_work_edge: if set, downscale before expensive ops (color-key / flood fill).
    Used for live mini-previews so large photos stay responsive. Final export
    always leaves this None for full quality.
    """
    try:
        with Image.open(img_path) as im:
            try:
                im = ImageOps.exif_transpose(im)
            except Exception:
                pass

            had_transparency = JPGtoPNGEditor._has_existing_transparency(im)
            im = im.convert('RGBA')
            if not had_transparency:
                had_transparency = JPGtoPNGEditor._has_existing_transparency(im)

            # Fast path for UI preview: shrink early so color-key runs on ~0.5–1 MP max
            work_settings = settings
            if max_work_edge is not None:
                max_work_edge = max(int(max_work_edge), 64)
                full_w, full_h = im.size
                long_edge = max(full_w, full_h)
                if long_edge > max_work_edge:
                    scale = max_work_edge / float(long_edge)
                    im = im.resize(
                        (max(1, int(full_w * scale)), max(1, int(full_h * scale))),
                        _preview_resize_filter(),
                    )
                    # Scale absolute resize targets so proportions still match
                    def _scale_dim(s):
                        s = str(s or "").strip()
                        if not s:
                            return ""
                        try:
                            return str(max(1, int(round(int(s) * scale))))
                        except ValueError:
                            return s
                    work_settings = replace(
                        settings,
                        resize_w=_scale_dim(settings.resize_w),
                        resize_h=_scale_dim(settings.resize_h),
                    )

            if work_settings.mirror:
                im = im.transpose(Image.FLIP_LEFT_RIGHT)

            want_key = work_settings.make_transparent
            if had_transparency:
                im = JPGtoPNGEditor._normalize_existing_alpha(im)
            elif want_key:
                im = JPGtoPNGEditor.make_background_transparent(
                    im,
                    work_settings.bg_color,
                    work_settings.tolerance,
                    protect_interior=work_settings.protect_interior,
                )

            keep_alpha = had_transparency or want_key

            rot = work_settings.rotation % 360
            if rot != 0:
                fillcolor = (0, 0, 0, 0) if keep_alpha else (255, 255, 255, 255)
                im = im.rotate(-rot, expand=True, fillcolor=fillcolor)

            orig_w, orig_h = im.size
            new_w, new_h = _target_size(
                orig_w, orig_h, work_settings.resize_w, work_settings.resize_h,
            )
            if (new_w, new_h) != (orig_w, orig_h):
                filt = _preview_resize_filter() if max_work_edge is not None else Image.LANCZOS
                im = im.resize((new_w, new_h), filt)

            if not keep_alpha and im.mode == 'RGBA':
                bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
                im = Image.alpha_composite(bg, im).convert('RGB')

            # Detach from context manager: copy pixels before file closes
            return im.copy()
    except Exception as e:
        print(f"Error processing {img_path}: {e}", file=sys.stderr)
        return None


def _batch_worker(payload):
    """Process one image and write PNG. Must be top-level for ProcessPoolExecutor.

    payload: (src_path, out_path, settings_dict)
    returns: dict with ok, name, error
    """
    src_path, out_path, settings_dict = payload
    name = os.path.basename(src_path)
    try:
        settings = BatchSettings(**settings_dict)
        processed = process_image_core(src_path, settings)
        if processed is None:
            return {'ok': False, 'name': name, 'error': 'processing failed'}

        if settings.fast_png:
            # Fast zlib, skip multi-pass optimize — typically much quicker, slightly larger files
            processed.save(out_path, format='PNG', optimize=False, compress_level=1)
        else:
            processed.save(out_path, format='PNG', optimize=True)

        return {'ok': True, 'name': name, 'error': None}
    except Exception as e:
        return {'ok': False, 'name': name, 'error': str(e)}


def _unique_out_path(out_dir, base_name, reserved):
    """Pick name.png / name_N.png that does not exist and is not already reserved."""
    out_path = os.path.join(out_dir, f"{base_name}.png")
    counter = 1
    while out_path in reserved or os.path.exists(out_path):
        out_path = os.path.join(out_dir, f"{base_name}_{counter}.png")
        counter += 1
    reserved.add(out_path)
    return out_path


def _batch_worker_count(job_count):
    cpus = os.cpu_count() or 2
    return max(1, min(cpus, job_count, _MAX_BATCH_WORKERS))


# Filename tags used to auto-pair white/black dual-plate renders.
# Longer tags first so "_on_white" wins over "_white".
_ALPHA_WHITE_TAGS = (
    '_on_white', '-on-white', '_onwhite', '-onwhite',
    '_bg_white', '-bg-white', '_bgwhite', '-bgwhite',
    '_white', '-white', '_wbg', '-wbg',
)
_ALPHA_BLACK_TAGS = (
    '_on_black', '-on-black', '_onblack', '-onblack',
    '_bg_black', '-bg-black', '_bgblack', '-bgblack',
    '_black', '-black', '_bbg', '-bbg',
)


def _alpha_plate_base(stem):
    """Strip white/black plate tags from a filename stem. Returns (base, plate) or None.

    plate is 'white', 'black', or None if no tag matched.
    """
    lower = stem.lower()
    for tag in _ALPHA_WHITE_TAGS:
        if lower.endswith(tag):
            return stem[: len(stem) - len(tag)], 'white'
    for tag in _ALPHA_BLACK_TAGS:
        if lower.endswith(tag):
            return stem[: len(stem) - len(tag)], 'black'
    return stem, None


def _rgb_luma(rgb):
    """Luma (0–255) from an RGB triple or last-axis-3 array."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def estimate_background_rgb_from_array(arr, max_corner=48):
    """Estimate plate background RGB from corners + outer border.

    Dual-plate renders almost always leave pure (or near-pure) background at the
    corners and frame. Median is used so a subject touching one edge does not
    dominate. Returns float32 shape (3,) in 0–255.
    """
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("expected HxWx3 RGB array")

    h, w = arr.shape[:2]
    if h < 2 or w < 2:
        return np.mean(arr.reshape(-1, arr.shape[2])[:, :3], axis=0).astype(np.float32)

    # Cap corner size so full-res plates stay cheap to sample
    cs = max(2, min(min(h, w) // 12, int(max_corner)))
    corners = np.concatenate([
        arr[:cs, :cs, :3].reshape(-1, 3),
        arr[:cs, -cs:, :3].reshape(-1, 3),
        arr[-cs:, :cs, :3].reshape(-1, 3),
        arr[-cs:, -cs:, :3].reshape(-1, 3),
    ], axis=0)
    corner_med = np.median(corners, axis=0)

    # Subsample long borders for speed / stability
    def _row_sample(row):
        n = row.shape[0]
        if n <= 256:
            return row[:, :3]
        idx = np.linspace(0, n - 1, 256, dtype=np.int32)
        return row[idx, :3]

    border_parts = [
        _row_sample(arr[0]),
        _row_sample(arr[-1]),
    ]
    if h > 2:
        left = arr[1:-1, 0, :3]
        right = arr[1:-1, -1, :3]
        if left.shape[0] > 256:
            idx = np.linspace(0, left.shape[0] - 1, 256, dtype=np.int32)
            left, right = left[idx], right[idx]
        border_parts.extend([left, right])

    border = np.concatenate(border_parts, axis=0)
    border_med = np.median(border, axis=0) if border.size else corner_med

    # Prefer corners; blend a bit of border for stability
    bg = 0.75 * corner_med + 0.25 * border_med
    return np.clip(bg, 0.0, 255.0).astype(np.float32)


def estimate_plate_background_luma(img_path, sample_max=256):
    """Estimate background brightness (0–255) from corners + border pixels.

    Used to assign white vs black plates when filenames are arbitrary.
    """
    with Image.open(img_path) as im:
        try:
            im = ImageOps.exif_transpose(im)
        except Exception:
            pass
        im = im.convert('RGB')
        w, h = im.size
        if w < 2 or h < 2:
            arr = np.asarray(im, dtype=np.float32)
            return float(np.mean(_rgb_luma(arr)))

        # Downscale for speed — only structure of the border matters
        long_edge = max(w, h)
        if long_edge > sample_max:
            scale = sample_max / float(long_edge)
            im = im.resize(
                (max(2, int(w * scale)), max(2, int(h * scale))),
                _preview_resize_filter(),
            )

        arr = np.asarray(im, dtype=np.float32)
        bg = estimate_background_rgb_from_array(arr)
        return float(_rgb_luma(bg))


def assign_white_black_plates_by_luma(path_a, path_b):
    """Return (white_path, black_path, white_luma, black_luma) from background brightness.

    The brighter-background image is treated as the white plate.
    """
    la = estimate_plate_background_luma(path_a)
    lb = estimate_plate_background_luma(path_b)
    if la >= lb:
        return path_a, path_b, la, lb
    return path_b, path_a, lb, la


# Residual alpha floor/ceiling after recovery (fraction 0–1).
# Clears ghost BG from plate noise without eating soft-edge fringe.
_ALPHA_FLOOR = 2.0 / 255.0
_ALPHA_CEIL = 1.0 - _ALPHA_FLOOR
# Minimum measured white−black BG separation before falling back to ideal 255/0.
_MIN_PLATE_BG_SEP = 32.0


def recover_alpha_from_plates(white_img, black_img):
    """Recover true RGBA from the same subject on white-BG and black-BG plates.

    Compositing model (per channel, 0..255), with *measured* plate backgrounds
    B_w and B_b (estimated from corners/borders; fall back to 255 and 0 when
    separation is too weak):

        C_white = α · F + (1 − α) · B_w
        C_black = α · F + (1 − α) · B_b

    Therefore:
        α = 1 − (C_white − C_black) / (B_w − B_b)
        F = (C_black − (1 − α) · B_b) / α   (when α > 0)

    Channel alphas are averaged (noise-stable). Near-zero alpha is floored to
    fully transparent so slightly off-white/off-black plates do not leave a
    ghost background. Images must match in size; if not, the black plate is
    resized to the white plate with LANCZOS.
    """
    white_rgb = white_img.convert('RGB')
    black_rgb = black_img.convert('RGB')

    if white_rgb.size != black_rgb.size:
        black_rgb = black_rgb.resize(white_rgb.size, Image.LANCZOS)

    w = np.asarray(white_rgb, dtype=np.float32)
    b = np.asarray(black_rgb, dtype=np.float32)

    # Measure actual plate backgrounds (handles 250-ish white / 5-ish black exports)
    b_w = estimate_background_rgb_from_array(w)
    b_b = estimate_background_rgb_from_array(b)
    denom = b_w - b_b  # per-channel expected C_w − C_b when α = 0

    # If plates are mis-ordered or nearly identical BG, use ideal pure plates
    if float(np.mean(denom)) < _MIN_PLATE_BG_SEP:
        b_w = np.array([255.0, 255.0, 255.0], dtype=np.float32)
        b_b = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        denom = b_w - b_b
    else:
        # Avoid division blow-ups on a single weak channel (e.g. tinted BG)
        denom = np.maximum(denom, _MIN_PLATE_BG_SEP)

    # Ideal: C_w >= C_b. Noise can violate this — clamp the difference.
    delta = np.clip(w - b, 0.0, None)
    # Cap at measured empty-BG separation so α cannot go negative from overshoot
    delta = np.minimum(delta, denom.reshape(1, 1, 3))

    # Per-channel alpha, then mean across RGB (more stable than max on noisy plates).
    a_ch = 1.0 - (delta / denom.reshape(1, 1, 3))
    alpha = np.clip(np.mean(a_ch, axis=2), 0.0, 1.0)

    # Un-premultiply using measured backgrounds. Blend black/white estimates
    # for mid-alphas to reduce plate noise.
    a_safe = np.maximum(alpha, 1e-4)[:, :, np.newaxis]
    inv_a = 1.0 - a_safe
    fg_black = (b - inv_a * b_b.reshape(1, 1, 3)) / a_safe
    fg_white = (w - inv_a * b_w.reshape(1, 1, 3)) / a_safe
    # Weight toward black plate near full opacity; average more in the fringe.
    mid = (4.0 * alpha * (1.0 - alpha))[:, :, np.newaxis]  # 0 at ends, 1 at 0.5
    fg = fg_black * (1.0 - 0.5 * mid) + fg_white * (0.5 * mid)
    fg = np.clip(fg, 0.0, 255.0)

    # Clean residual ghost BG / force solid cores without harming soft edges
    empty = alpha <= _ALPHA_FLOOR
    solid = alpha >= _ALPHA_CEIL
    alpha = alpha.copy()
    alpha[empty] = 0.0
    alpha[solid] = 1.0
    fg[empty] = 0.0

    out = np.empty((alpha.shape[0], alpha.shape[1], 4), dtype=np.float32)
    out[:, :, :3] = fg
    out[:, :, 3] = alpha * 255.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode='RGBA')


def _apply_geometry(im, mirror, rotation, resize_w, resize_h, keep_alpha=True):
    """Mirror, rotate, and resize a PIL image (shared by color-key and dual-plate paths)."""
    if mirror:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)

    rot = int(rotation) % 360
    if rot != 0:
        fillcolor = (0, 0, 0, 0) if keep_alpha else (255, 255, 255, 255)
        if im.mode != 'RGBA' and keep_alpha:
            im = im.convert('RGBA')
        im = im.rotate(-rot, expand=True, fillcolor=fillcolor)

    orig_w, orig_h = im.size
    new_w, new_h = _target_size(orig_w, orig_h, resize_w, resize_h)
    if (new_w, new_h) != (orig_w, orig_h):
        im = im.resize((new_w, new_h), Image.LANCZOS)
    return im


def process_alpha_recovery_pair(white_path, black_path, settings: BatchSettings,
                                max_work_edge=None):
    """Load dual plates, recover alpha, optionally apply geometry. Returns PIL Image or None.

    max_work_edge: if set, downscale plates before recovery (live mini-preview path).
    """
    try:
        with Image.open(white_path) as w_im, Image.open(black_path) as b_im:
            try:
                w_im = ImageOps.exif_transpose(w_im)
            except Exception:
                pass
            try:
                b_im = ImageOps.exif_transpose(b_im)
            except Exception:
                pass
            # Detach pixels before context exits
            w_im = w_im.copy()
            b_im = b_im.copy()

        work_settings = settings
        if max_work_edge is not None:
            max_work_edge = max(int(max_work_edge), 64)
            full_w, full_h = w_im.size
            long_edge = max(full_w, full_h)
            if long_edge > max_work_edge:
                scale = max_work_edge / float(long_edge)
                filt = _preview_resize_filter()
                w_im = w_im.resize(
                    (max(1, int(full_w * scale)), max(1, int(full_h * scale))), filt,
                )
                bw, bh = b_im.size
                b_im = b_im.resize(
                    (max(1, int(bw * scale)), max(1, int(bh * scale))), filt,
                )

                def _scale_dim(s):
                    s = str(s or "").strip()
                    if not s:
                        return ""
                    try:
                        return str(max(1, int(round(int(s) * scale))))
                    except ValueError:
                        return s

                work_settings = replace(
                    settings,
                    resize_w=_scale_dim(settings.resize_w),
                    resize_h=_scale_dim(settings.resize_h),
                )

        recovered = recover_alpha_from_plates(w_im, b_im)
        recovered = _apply_geometry(
            recovered,
            work_settings.mirror,
            work_settings.rotation,
            work_settings.resize_w,
            work_settings.resize_h,
            keep_alpha=True,
        )
        return recovered
    except Exception as e:
        print(f"Error recovering alpha from plates: {e}", file=sys.stderr)
        return None


def _batch_alpha_worker(payload):
    """Process one dual-plate pair and write PNG. Top-level for ProcessPoolExecutor.

    payload: (white_path, black_path, out_path, settings_dict)
    """
    white_path, black_path, out_path, settings_dict = payload
    name = os.path.basename(out_path)
    try:
        settings = BatchSettings(**settings_dict)
        processed = process_alpha_recovery_pair(white_path, black_path, settings)
        if processed is None:
            return {'ok': False, 'name': name, 'error': 'alpha recovery failed'}

        if settings.fast_png:
            processed.save(out_path, format='PNG', optimize=False, compress_level=1)
        else:
            processed.save(out_path, format='PNG', optimize=True)

        return {'ok': True, 'name': name, 'error': None}
    except Exception as e:
        return {'ok': False, 'name': name, 'error': str(e)}


class JPGtoPNGEditor:
    # Subtle dark palette
    COLORS = {
        'bg': '#1a1b1f',
        'surface': '#23242a',
        'surface2': '#2c2d35',
        'border': '#3a3b45',
        'border_soft': '#32333c',
        'text': '#e6e6ec',
        'text_dim': '#9b9ba8',
        'text_muted': '#6e6e7a',
        'accent': '#6b8afd',
        'accent_hover': '#849efd',
        'accent_pressed': '#5570e0',
        'accent_text': '#ffffff',
        'input_bg': '#16171c',
        'select_bg': '#3d4f8a',
        'select_fg': '#ffffff',
        'success': '#6bcf8e',
        'trough': '#16171c',
        'slider': '#6b8afd',
    }

    def __init__(self, root):
        self.root = root
        self.root.title("Tuna Image Editor")
        # Initial size is applied in _fit_window_to_content() after the UI is built
        # so the default open size includes every control (no bottom clipping).

        # State
        self.image_paths = []          # Full paths of loaded images
        self.rotation = 0              # Current rotation in degrees (0, 90, 180, 270)
        self.bg_color = (255, 255, 255)  # RGB background color to remove
        self.preview_images = {}       # Keep PhotoImage refs alive (full preview window)
        self.mini_preview_photo = None  # PhotoImage ref for output-panel mini preview
        self._mini_preview_after_id = None
        self._mini_preview_gen = 0     # Bumps to drop stale async preview results
        self._checkerboard_cache = {}  # (w, h, cell) -> RGBA Image

        # Tkinter Variables
        self.mirror_var = tk.BooleanVar(value=False)
        self.make_transparent_var = tk.BooleanVar(value=True)
        # Keep key-color regions that are enclosed by outlines (e.g. white fill inside a character)
        self.protect_interior_var = tk.BooleanVar(value=True)
        self.resize_w_var = tk.StringVar(value="")
        self.resize_h_var = tk.StringVar(value="")
        self.tolerance_var = tk.IntVar(value=25)
        self.status_var = tk.StringVar(value="Ready — load JPG or PNG images to begin.")
        self.output_dir_var = tk.StringVar(value="")
        # Default on: faster batch writes (slightly larger PNGs). Off = optimize=True.
        self.fast_png_var = tk.BooleanVar(value=True)

        # Dual-plate alpha recovery (white-BG + black-BG versions of the same graphic)
        self.alpha_white_path = None
        self.alpha_black_path = None

        # Batch convert state (background thread + process pool)
        self._batch_queue = Queue()
        self._batch_running = False
        self._batch_after_id = None

        self._setup_styles()
        self._build_ui()
        self._wire_mini_preview_triggers()
        self._load_settings()
        self._fit_window_to_content()

    def _fit_window_to_content(self):
        """Size and center the window so the full control layout is visible by default.

        Uses the widget tree's requested size after layout, with a floor for the
        two-column settings + output preview, then clamps to the screen so we
        never open larger than the display (taskbar margin reserved).
        """
        self.root.update_idletasks()

        need_w = self.root.winfo_reqwidth() + 24
        need_h = self.root.winfo_reqheight() + 48
        # Floors: wide enough for two settings columns; tall enough for
        # alpha-recovery actions, convert button, mini preview, and status bar.
        need_w = max(need_w, 1360)
        need_h = max(need_h, 960)

        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        max_w = max(sw - 48, 900)
        max_h = max(sh - 96, 640)

        win_w = min(need_w, max_w)
        win_h = min(need_h, max_h)

        # Keep a usable minimum so shrinking the window does not hide bottom controls
        # immediately; still never above the actual window size.
        min_w = min(max(1200, int(need_w * 0.88)), win_w)
        min_h = min(max(900, int(need_h * 0.94)), win_h)
        self.root.minsize(min_w, min_h)
        self.root.geometry(f"{win_w}x{win_h}")

        self.root.update_idletasks()
        x = max(0, (sw - win_w) // 2)
        y = max(0, (sh - win_h) // 2)
        self.root.geometry(f"+{x}+{y}")

    def _setup_styles(self):
        c = self.COLORS
        self.root.configure(bg=c['bg'])

        style = ttk.Style()
        try:
            style.theme_use('clam')
        except Exception:
            pass

        font_ui = ('Segoe UI', 10)
        font_ui_sm = ('Segoe UI', 9)
        font_title = ('Segoe UI', 15, 'bold')
        font_header = ('Segoe UI', 11, 'bold')
        font_section = ('Segoe UI', 9, 'bold')
        font_btn = ('Segoe UI', 10)
        font_btn_accent = ('Segoe UI', 10, 'bold')

        # Base surfaces
        style.configure('.', background=c['bg'], foreground=c['text'],
                        fieldbackground=c['input_bg'], bordercolor=c['border'],
                        darkcolor=c['surface'], lightcolor=c['surface2'],
                        troughcolor=c['trough'], font=font_ui)

        style.configure('TFrame', background=c['bg'])
        style.configure('Surface.TFrame', background=c['surface'])
        style.configure('Card.TFrame', background=c['surface2'])

        style.configure('TLabel', background=c['bg'], foreground=c['text'], font=font_ui)
        style.configure('Surface.TLabel', background=c['surface'], foreground=c['text'])
        style.configure('Title.TLabel', background=c['bg'], foreground=c['text'], font=font_title)
        style.configure('Header.TLabel', background=c['surface'], foreground=c['text'], font=font_header)
        style.configure('Muted.TLabel', background=c['surface'], foreground=c['text_dim'], font=font_ui_sm)
        style.configure('Hint.TLabel', background=c['surface'], foreground=c['text_muted'], font=font_ui_sm)
        style.configure('Status.TLabel', background=c['surface2'], foreground=c['text_dim'], font=font_ui_sm)
        style.configure('Success.TLabel', background=c['surface'], foreground=c['success'], font=font_ui_sm)
        style.configure('Dim.TLabel', background=c['bg'], foreground=c['text_dim'], font=font_ui_sm)

        # Buttons — roomy padding so text is never clipped
        style.configure('TButton', background=c['surface2'], foreground=c['text'],
                        bordercolor=c['border'], lightcolor=c['surface2'], darkcolor=c['surface'],
                        focuscolor=c['accent'], font=font_btn, padding=(14, 8))
        style.map('TButton',
                  background=[('active', c['border']), ('pressed', c['border_soft']),
                              ('disabled', c['surface'])],
                  foreground=[('disabled', c['text_muted'])],
                  bordercolor=[('active', c['accent']), ('focus', c['accent'])])

        style.configure('Accent.TButton', background=c['accent'], foreground=c['accent_text'],
                        bordercolor=c['accent'], lightcolor=c['accent_hover'],
                        darkcolor=c['accent_pressed'], font=font_btn_accent, padding=(16, 10))
        style.map('Accent.TButton',
                  background=[('active', c['accent_hover']), ('pressed', c['accent_pressed']),
                              ('disabled', c['border'])],
                  foreground=[('disabled', c['text_muted'])],
                  bordercolor=[('active', c['accent_hover']), ('pressed', c['accent_pressed'])])

        style.configure('Ghost.TButton', background=c['surface'], foreground=c['text'],
                        bordercolor=c['border'], padding=(12, 7))
        style.map('Ghost.TButton',
                  background=[('active', c['surface2']), ('pressed', c['border_soft'])])

        # Checkbuttons
        style.configure('TCheckbutton', background=c['surface'], foreground=c['text'],
                        font=font_ui, padding=(2, 4), focuscolor=c['surface'])
        style.map('TCheckbutton',
                  background=[('active', c['surface'])],
                  foreground=[('active', c['text'])],
                  indicatorcolor=[('selected', c['accent']), ('!selected', c['input_bg'])])

        # Labelframes (cards)
        style.configure('TLabelframe', background=c['surface'], foreground=c['text'],
                        bordercolor=c['border'], lightcolor=c['border_soft'],
                        darkcolor=c['border'], relief='solid', borderwidth=1)
        style.configure('TLabelframe.Label', background=c['surface'], foreground=c['text_dim'],
                        font=font_section)

        # Inputs
        style.configure('TEntry', fieldbackground=c['input_bg'], foreground=c['text'],
                        insertcolor=c['text'], bordercolor=c['border'],
                        lightcolor=c['border'], darkcolor=c['border'], padding=6)
        style.map('TEntry',
                  fieldbackground=[('focus', c['input_bg'])],
                  bordercolor=[('focus', c['accent'])])

        style.configure('TScale', background=c['surface'], troughcolor=c['trough'],
                        bordercolor=c['border'], lightcolor=c['slider'], darkcolor=c['slider'])
        style.configure('Horizontal.TScale', background=c['surface'], troughcolor=c['trough'])

        style.configure('TScrollbar', background=c['surface2'], troughcolor=c['bg'],
                        bordercolor=c['border'], arrowcolor=c['text_dim'],
                        lightcolor=c['surface2'], darkcolor=c['surface2'])
        style.map('TScrollbar',
                  background=[('active', c['border']), ('pressed', c['accent'])])

        style.configure('TProgressbar', background=c['accent'], troughcolor=c['trough'],
                        bordercolor=c['border'], lightcolor=c['accent'], darkcolor=c['accent'],
                        thickness=10)
        style.configure('Horizontal.TProgressbar', background=c['accent'], troughcolor=c['trough'])

        style.configure('TSeparator', background=c['border'])
        style.configure('TPanedwindow', background=c['bg'])
        style.configure('Sash', sashthickness=6, gripcount=0)

    def _build_ui(self):
        c = self.COLORS

        # Status bar first (side=BOTTOM) so it always stays visible and does not
        # compete with the expanding main shell for the last pixels of height.
        status_bar = ttk.Frame(self.root, style='Card.TFrame', padding=(14, 8))
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)
        self.status_label = ttk.Label(
            status_bar,
            textvariable=self.status_var,
            style='Status.TLabel',
            wraplength=1000,
            justify=tk.LEFT,
        )
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Outer shell fills remaining space above the status bar
        shell = ttk.Frame(self.root, style='TFrame', padding=(14, 12, 14, 8))
        shell.pack(fill=tk.BOTH, expand=True)

        # ========== HEADER ==========
        header = ttk.Frame(shell, style='TFrame')
        header.pack(fill=tk.X, pady=(0, 12))

        title_block = ttk.Frame(header, style='TFrame')
        title_block.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Label(title_block, text="Tuna", style='Title.TLabel').pack(anchor=tk.W)
        ttk.Label(title_block, text="Batch image editor  ·  JPG & PNG",
                  style='Dim.TLabel').pack(anchor=tk.W, pady=(2, 0))

        header_actions = ttk.Frame(header, style='TFrame')
        header_actions.pack(side=tk.RIGHT)
        ttk.Button(header_actions, text="Clear all", command=self.clear_images,
                   style='Ghost.TButton').pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(header_actions, text="Load images…", command=self.load_images,
                   style='Accent.TButton').pack(side=tk.LEFT)

        # ========== MAIN (3 columns) ==========
        main_pane = ttk.PanedWindow(shell, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True)

        # ---- LEFT: Image list ----
        list_frame = ttk.LabelFrame(main_pane, text="  Images  ", padding=(12, 10))
        main_pane.add(list_frame, weight=1)

        drop_hint = "Drag & drop JPG/PNG here" if DND_AVAILABLE else "Use Load images to add files"
        ttk.Label(list_frame, text=drop_hint, style='Hint.TLabel').pack(anchor=tk.W, pady=(0, 8))

        list_inner = ttk.Frame(list_frame, style='Surface.TFrame')
        list_inner.pack(fill=tk.BOTH, expand=True)

        self.listbox = tk.Listbox(
            list_inner,
            selectmode=tk.EXTENDED,
            height=14,
            font=('Segoe UI', 10),
            activestyle='none',
            borderwidth=0,
            highlightthickness=1,
            highlightbackground=c['border'],
            highlightcolor=c['accent'],
            bg=c['input_bg'],
            fg=c['text'],
            selectbackground=c['select_bg'],
            selectforeground=c['select_fg'],
            relief=tk.FLAT,
            exportselection=False,
        )
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.listbox.bind('<<ListboxSelect>>', self.on_list_select)

        if DND_AVAILABLE:
            try:
                self.listbox.drop_target_register(DND_FILES)
                self.listbox.dnd_bind('<<Drop>>', self.on_file_drop)
            except Exception:
                pass

        scrollbar = ttk.Scrollbar(list_inner, orient=tk.VERTICAL, command=self.listbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, padx=(4, 0))
        self.listbox.config(yscrollcommand=scrollbar.set)

        list_btns = ttk.Frame(list_frame, style='Surface.TFrame')
        list_btns.pack(fill=tk.X, pady=(10, 0))
        ttk.Button(list_btns, text="Remove selected", command=self.remove_selected,
                   style='Ghost.TButton').pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        ttk.Button(list_btns, text="Clear list", command=self.clear_images,
                   style='Ghost.TButton').pack(side=tk.LEFT, fill=tk.X, expand=True)

        # ---- MIDDLE: Settings (two columns so height stays manageable) ----
        settings_frame = ttk.LabelFrame(main_pane, text="  Edit settings  ", padding=(12, 10))
        main_pane.add(settings_frame, weight=3)

        settings_host = ttk.Frame(settings_frame, style='Surface.TFrame')
        settings_host.pack(fill=tk.BOTH, expand=True)
        settings_host.columnconfigure(0, weight=1, uniform='settings_cols')
        settings_host.columnconfigure(1, weight=1, uniform='settings_cols')
        settings_host.rowconfigure(1, weight=1)

        ttk.Label(
            settings_host,
            text="Settings apply to every image in the list.  Geometry (resize / mirror / rotate) also applies after alpha recovery.",
            style='Hint.TLabel',
            wraplength=560,
        ).grid(row=0, column=0, columnspan=2, sticky=tk.EW, pady=(0, 8))

        # Hint wrap length for each settings column (updated on resize)
        col_hint_wrap = 280

        left_col = ttk.Frame(settings_host, style='Surface.TFrame')
        left_col.grid(row=1, column=0, sticky=tk.NSEW, padx=(0, 6))
        right_col = ttk.Frame(settings_host, style='Surface.TFrame')
        right_col.grid(row=1, column=1, sticky=tk.NSEW, padx=(6, 0))

        # ===== LEFT COLUMN: Resize + Transform + Color-key transparency =====
        # Resize
        res_frame = ttk.LabelFrame(left_col, text="  Resize  ", padding=(10, 8))
        res_frame.pack(fill=tk.X, pady=(0, 8))
        res_frame.columnconfigure(1, weight=1)
        res_frame.columnconfigure(3, weight=1)

        ttk.Label(res_frame, text="Width", style='Surface.TLabel').grid(
            row=0, column=0, sticky=tk.W, padx=(0, 6), pady=2)
        self.w_entry = ttk.Entry(res_frame, textvariable=self.resize_w_var, width=8)
        self.w_entry.grid(row=0, column=1, sticky=tk.EW, padx=(0, 10), pady=2)

        ttk.Label(res_frame, text="Height", style='Surface.TLabel').grid(
            row=0, column=2, sticky=tk.W, padx=(0, 6), pady=2)
        self.h_entry = ttk.Entry(res_frame, textvariable=self.resize_h_var, width=8)
        self.h_entry.grid(row=0, column=3, sticky=tk.EW, pady=2)

        ttk.Label(
            res_frame,
            text="Blank = original.  One value keeps aspect.  Both stretches.",
            style='Hint.TLabel',
            wraplength=col_hint_wrap,
            justify=tk.LEFT,
        ).grid(row=1, column=0, columnspan=4, sticky=tk.EW, pady=(8, 0))

        # Transform
        trans_frame = ttk.LabelFrame(left_col, text="  Transform  ", padding=(10, 8))
        trans_frame.pack(fill=tk.X, pady=(0, 8))

        self.mirror_check = ttk.Checkbutton(
            trans_frame,
            text="Mirror horizontally",
            variable=self.mirror_var,
        )
        self.mirror_check.pack(anchor=tk.W, pady=(0, 6))

        rot_row = ttk.Frame(trans_frame, style='Surface.TFrame')
        rot_row.pack(fill=tk.X)

        ttk.Label(rot_row, text="Rotation", style='Surface.TLabel').pack(side=tk.LEFT)
        self.rot_label = ttk.Label(rot_row, text="0°", style='Header.TLabel', width=4)
        self.rot_label.pack(side=tk.LEFT, padx=(8, 10))

        ttk.Button(rot_row, text="−90°", command=lambda: self.change_rotation(-90),
                   style='Ghost.TButton').pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(rot_row, text="+90°", command=lambda: self.change_rotation(90),
                   style='Ghost.TButton').pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(rot_row, text="Reset", command=self.reset_rotation,
                   style='Ghost.TButton').pack(side=tk.LEFT)

        # Transparency (color key)
        bg_frame = ttk.LabelFrame(left_col, text="  Transparent background  ", padding=(10, 8))
        bg_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 0))

        self.trans_check = ttk.Checkbutton(
            bg_frame,
            text="Make background transparent (color key)",
            variable=self.make_transparent_var,
        )
        self.trans_check.pack(anchor=tk.W, pady=(0, 4))

        self.protect_check = ttk.Checkbutton(
            bg_frame,
            text="Keep key color inside outlines",
            variable=self.protect_interior_var,
        )
        self.protect_check.pack(anchor=tk.W, pady=(0, 8))

        color_row = ttk.Frame(bg_frame, style='Surface.TFrame')
        color_row.pack(fill=tk.X, pady=(0, 4))

        ttk.Label(color_row, text="Key", style='Surface.TLabel').pack(side=tk.LEFT)
        self.color_canvas = tk.Canvas(
            color_row, width=28, height=22, bg='#FFFFFF',
            highlightthickness=1, highlightbackground=c['border'],
            bd=0, relief=tk.FLAT, cursor='hand2',
        )
        self.color_canvas.pack(side=tk.LEFT, padx=(8, 8))
        self.color_canvas.bind("<Button-1>", lambda e: self.choose_bg_color())

        self.color_label = ttk.Label(color_row, text="RGB (255, 255, 255)", style='Muted.TLabel')
        self.color_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        color_btns = ttk.Frame(bg_frame, style='Surface.TFrame')
        color_btns.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(color_btns, text="Pick from image", command=self.pick_color_from_image,
                   style='Ghost.TButton').pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(color_btns, text="Custom…", command=self.choose_bg_color,
                   style='Ghost.TButton').pack(side=tk.LEFT, fill=tk.X, expand=True)

        tol_label_row = ttk.Frame(bg_frame, style='Surface.TFrame')
        tol_label_row.pack(fill=tk.X, pady=(8, 2))
        ttk.Label(tol_label_row, text="Tolerance", style='Surface.TLabel').pack(side=tk.LEFT)
        self.tol_value_label = ttk.Label(tol_label_row, text="25", style='Header.TLabel', width=4)
        self.tol_value_label.pack(side=tk.LEFT, padx=(8, 0))

        self.tol_scale = ttk.Scale(
            bg_frame, from_=0, to=100, variable=self.tolerance_var,
            orient=tk.HORIZONTAL, command=self._on_tolerance_change,
        )
        self.tol_scale.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(
            bg_frame,
            text=(
                "Pick the background from the photo. Outside-connected key color "
                "becomes transparent; enclosed fills stay solid. Raise tolerance for "
                "noisy BGs. Existing PNG alpha is kept (color key skipped)."
            ),
            style='Hint.TLabel',
            wraplength=col_hint_wrap,
            justify=tk.LEFT,
        ).pack(anchor=tk.W)

        # ===== RIGHT COLUMN: Dual-plate alpha recovery =====
        alpha_frame = ttk.LabelFrame(
            right_col,
            text="  Alpha recovery (white + black)  ",
            padding=(10, 8),
        )
        alpha_frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            alpha_frame,
            text=(
                "Same graphic on pure white and pure black → true per-pixel alpha "
                "(soft edges). More accurate than color key when both plates exist."
            ),
            style='Hint.TLabel',
            wraplength=col_hint_wrap,
            justify=tk.LEFT,
        ).pack(anchor=tk.W, pady=(0, 8))

        # White plate
        white_row = ttk.Frame(alpha_frame, style='Surface.TFrame')
        white_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(white_row, text="White", style='Surface.TLabel', width=6).pack(side=tk.LEFT)
        self.alpha_white_label = ttk.Label(
            white_row, text="(not set)", style='Muted.TLabel',
        )
        self.alpha_white_label.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 4))

        white_btns = ttk.Frame(alpha_frame, style='Surface.TFrame')
        white_btns.pack(fill=tk.X, pady=(0, 6))
        ttk.Button(
            white_btns, text="Selected", command=lambda: self._set_alpha_plate_from_selection('white'),
            style='Ghost.TButton',
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(
            white_btns, text="Browse…", command=lambda: self._browse_alpha_plate('white'),
            style='Ghost.TButton',
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Black plate
        black_row = ttk.Frame(alpha_frame, style='Surface.TFrame')
        black_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(black_row, text="Black", style='Surface.TLabel', width=6).pack(side=tk.LEFT)
        self.alpha_black_label = ttk.Label(
            black_row, text="(not set)", style='Muted.TLabel',
        )
        self.alpha_black_label.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 4))

        black_btns = ttk.Frame(alpha_frame, style='Surface.TFrame')
        black_btns.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(
            black_btns, text="Selected", command=lambda: self._set_alpha_plate_from_selection('black'),
            style='Ghost.TButton',
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(
            black_btns, text="Browse…", command=lambda: self._browse_alpha_plate('black'),
            style='Ghost.TButton',
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        alpha_btns = ttk.Frame(alpha_frame, style='Surface.TFrame')
        alpha_btns.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(
            alpha_btns, text="Autodetect BG", command=self.autodetect_alpha_plates,
            style='Ghost.TButton',
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(
            alpha_btns, text="Auto-pair name", command=self.auto_pair_alpha_plates,
            style='Ghost.TButton',
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        alpha_btns2 = ttk.Frame(alpha_frame, style='Surface.TFrame')
        alpha_btns2.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(
            alpha_btns2, text="Clear", command=self.clear_alpha_plates,
            style='Ghost.TButton',
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        ttk.Button(
            alpha_btns2, text="Preview α", command=self.show_alpha_recovery_preview,
            style='Ghost.TButton',
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Button(
            alpha_frame,
            text="Recover alpha & save PNG",
            command=self.save_alpha_recovery,
            style='Accent.TButton',
        ).pack(fill=tk.X, pady=(4, 4), ipady=1)
        ttk.Button(
            alpha_frame,
            text="Save all paired plates",
            command=self.save_all_alpha_pairs,
            style='Ghost.TButton',
        ).pack(fill=tk.X, pady=(0, 6))

        ttk.Label(
            alpha_frame,
            text=(
                "Plates must match size & alignment. "
                "Autodetect BG compares border brightness (works with any filenames when "
                "exactly two images are loaded, or two are selected). "
                "Auto-pair name uses tags like logo_white + logo_black. "
                "Geometry from the left column is applied after recovery."
            ),
            style='Hint.TLabel',
            wraplength=col_hint_wrap,
            justify=tk.LEFT,
        ).pack(anchor=tk.W)

        # Preview spans both settings columns
        ttk.Button(
            settings_host,
            text="Preview selected image",
            command=self.show_preview,
            style='Accent.TButton',
        ).grid(row=2, column=0, columnspan=2, sticky=tk.EW, pady=(10, 0), ipady=2)

        # ---- RIGHT: Output ----
        action_frame = ttk.LabelFrame(main_pane, text="  Output  ", padding=(14, 12))
        main_pane.add(action_frame, weight=1)

        ttk.Label(action_frame, text="Save folder", style='Header.TLabel').pack(anchor=tk.W)

        self.output_label = ttk.Label(
            action_frame,
            text="No folder selected",
            style='Muted.TLabel',
            wraplength=260,
            justify=tk.LEFT,
        )
        self.output_label.pack(anchor=tk.W, fill=tk.X, pady=(6, 10))

        ttk.Button(action_frame, text="Choose folder…", command=self.choose_output_dir,
                   style='Ghost.TButton').pack(fill=tk.X)

        ttk.Checkbutton(
            action_frame,
            text="Faster PNG (slightly larger files)",
            variable=self.fast_png_var,
            command=self._save_settings,
        ).pack(anchor=tk.W, pady=(12, 0))
        ttk.Label(
            action_frame,
            text="Off = smaller files (slower). Batch uses multiple CPU cores either way.",
            style='Hint.TLabel',
            wraplength=260,
        ).pack(anchor=tk.W, pady=(4, 0))

        ttk.Separator(action_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=16)

        self.progress = ttk.Progressbar(action_frame, mode='determinate')
        self.progress.pack(fill=tk.X, pady=(0, 12))

        self.convert_btn = ttk.Button(
            action_frame,
            text="Convert & save all as PNG",
            command=self.save_all,
            style='Accent.TButton',
        )
        self.convert_btn.pack(fill=tk.X, ipady=4)

        ttk.Label(
            action_frame,
            text=(
                "What this does\n\n"
                "• JPG → PNG  (PNG stays PNG)\n"
                "• Applies resize, mirror, rotate\n"
                "• Optional transparent background\n"
                "• Dual-plate alpha recovery\n"
                "• Parallel multi-core convert\n"
                "• Saves as name.png  (or name_1.png)"
            ),
            style='Hint.TLabel',
            justify=tk.LEFT,
            wraplength=260,
        ).pack(anchor=tk.W, fill=tk.X, pady=(16, 0))

        # Mini live result preview (full-size available via Preview button / click)
        mini_frame = ttk.LabelFrame(action_frame, text="  Result preview  ", padding=(10, 8))
        mini_frame.pack(fill=tk.BOTH, expand=True, pady=(14, 0))

        self.mini_preview_caption = ttk.Label(
            mini_frame,
            text="Load an image to see a live result preview",
            style='Hint.TLabel',
            wraplength=240,
            justify=tk.LEFT,
        )
        self.mini_preview_caption.pack(anchor=tk.W, pady=(0, 6))

        # Fixed display area so layout doesn't jump; checkerboard shown via image composite
        self.mini_preview_canvas = tk.Canvas(
            mini_frame,
            width=240,
            height=200,
            bg=c['input_bg'],
            highlightthickness=1,
            highlightbackground=c['border'],
            highlightcolor=c['accent'],
            bd=0,
            cursor='hand2',
        )
        self.mini_preview_canvas.pack(fill=tk.BOTH, expand=True)
        self.mini_preview_canvas.bind('<Button-1>', lambda e: self.show_preview())
        self.mini_preview_canvas.bind('<Configure>', self._on_mini_preview_configure)
        self._mini_preview_img_id = None
        self._mini_preview_placeholder_id = self.mini_preview_canvas.create_text(
            120, 100,
            text="No image loaded",
            fill=c['text_muted'],
            font=('Segoe UI', 9),
            width=220,
            justify=tk.CENTER,
            tags='placeholder',
        )

        ttk.Label(
            mini_frame,
            text="Updates as you edit · click for full-size preview",
            style='Hint.TLabel',
            wraplength=240,
        ).pack(anchor=tk.W, pady=(6, 0))

        # Initial swatch / tolerance label
        self.update_color_swatch()
        self.tol_value_label.config(text=str(self.tolerance_var.get()))

    def _on_tolerance_change(self, val):
        self.tol_value_label.config(text=str(int(float(val))))
        # Debounce while dragging the slider; selection uses a much shorter delay.
        self._schedule_mini_preview(delay_ms=150)

    def _wire_mini_preview_triggers(self):
        """Refresh the output-panel mini preview when settings or selection change."""
        for var in (
            self.mirror_var,
            self.make_transparent_var,
            self.protect_interior_var,
            self.resize_w_var,
            self.resize_h_var,
        ):
            var.trace_add('write', lambda *_a: self._schedule_mini_preview(delay_ms=120))

    def _schedule_mini_preview(self, *_args, delay_ms=120):
        """Schedule a mini-preview rebuild. Selection uses a short delay; sliders longer."""
        if self._mini_preview_after_id is not None:
            try:
                self.root.after_cancel(self._mini_preview_after_id)
            except Exception:
                pass
        delay_ms = max(int(delay_ms), 0)
        self._mini_preview_after_id = self.root.after(delay_ms, self._update_mini_preview)

    def _preview_source_path(self):
        """Selected image, or first in the list."""
        if not self.image_paths:
            return None
        sel = self.listbox.curselection()
        if sel:
            idx = sel[0]
            if 0 <= idx < len(self.image_paths):
                return self.image_paths[idx]
        return self.image_paths[0]

    def _current_mini_preview_token(self):
        """Identity of what the mini preview should show (for dropping stale results).

        Prefer dual-plate alpha recovery when both plates are assigned.
        """
        if self.alpha_white_path and self.alpha_black_path:
            return ('alpha', self.alpha_white_path, self.alpha_black_path)
        path = self._preview_source_path()
        if path:
            return ('list', path)
        return None

    def _make_checkerboard(self, size, cell=10, c1=(42, 43, 50), c2=(58, 59, 69)):
        """RGBA checkerboard for visualizing transparency in previews (cached by size)."""
        w, h = size
        key = (w, h, cell, c1, c2)
        cached = self._checkerboard_cache.get(key)
        if cached is not None:
            return cached
        yy, xx = np.indices((h, w))
        mask = ((xx // cell) + (yy // cell)) % 2 == 0
        arr = np.empty((h, w, 3), dtype=np.uint8)
        arr[mask] = c1
        arr[~mask] = c2
        img = Image.fromarray(arr, mode='RGB').convert('RGBA')
        # Bound cache growth (panel resizes are few unique sizes)
        if len(self._checkerboard_cache) > 24:
            self._checkerboard_cache.clear()
        self._checkerboard_cache[key] = img
        return img

    def _fit_image(self, img, max_w, max_h, fast=False):
        w, h = img.size
        if w <= 0 or h <= 0:
            return img.copy()
        scale = min(max_w / w, max_h / h, 1.0)
        if scale < 1.0:
            filt = _preview_resize_filter() if fast else Image.LANCZOS
            return img.resize((max(1, int(w * scale)), max(1, int(h * scale))), filt)
        return img.copy()

    def _image_for_tk_display(self, img, max_w, max_h, fast=False):
        """Fit image and composite onto checkerboard so alpha is visible."""
        fitted = self._fit_image(img.convert('RGBA'), max_w, max_h, fast=fast)
        checker = self._make_checkerboard(fitted.size)
        composited = Image.alpha_composite(checker, fitted).convert('RGB')
        return composited

    def _on_mini_preview_configure(self, event):
        """Keep mini preview centered when the panel is resized."""
        cw, ch = event.width, event.height
        if self._mini_preview_img_id is not None:
            self.mini_preview_canvas.coords(self._mini_preview_img_id, cw // 2, ch // 2)
        if self.mini_preview_canvas.find_withtag('placeholder'):
            self.mini_preview_canvas.coords('placeholder', cw // 2, ch // 2)
            self.mini_preview_canvas.itemconfigure('placeholder', width=max(cw - 24, 100))

    def _clear_mini_preview(self, message="No image loaded"):
        c = self.COLORS
        self.mini_preview_photo = None
        self.mini_preview_canvas.delete('preview')
        self._mini_preview_img_id = None
        self.mini_preview_canvas.delete('placeholder')
        cw = max(self.mini_preview_canvas.winfo_width(), 240)
        ch = max(self.mini_preview_canvas.winfo_height(), 200)
        self._mini_preview_placeholder_id = self.mini_preview_canvas.create_text(
            cw // 2, ch // 2,
            text=message,
            fill=c['text_muted'],
            font=('Segoe UI', 9),
            width=max(cw - 24, 100),
            justify=tk.CENTER,
            tags='placeholder',
        )
        self.mini_preview_caption.config(text="Load an image to see a live result preview")

    def _update_mini_preview(self):
        """Kick off a fast, downscaled, async preview (list image or alpha recovery)."""
        self._mini_preview_after_id = None
        token = self._current_mini_preview_token()
        if not token:
            self._clear_mini_preview("No image loaded")
            return

        # Canvas display size (processing is capped a bit above this for sharpness)
        try:
            self.mini_preview_canvas.update_idletasks()
        except Exception:
            pass
        max_w = max(self.mini_preview_canvas.winfo_width() - 8, 120)
        max_h = max(self.mini_preview_canvas.winfo_height() - 8, 100)
        # ~2× panel size is enough for a crisp mini preview; keeps color-key cheap
        work_edge = int(min(max(max(max_w, max_h) * 2.2, 320), 640))

        settings = self._snapshot_batch_settings()
        self._mini_preview_gen += 1
        gen = self._mini_preview_gen

        def worker():
            try:
                if token[0] == 'alpha':
                    _, white_path, black_path = token
                    processed = process_alpha_recovery_pair(
                        white_path, black_path, settings, max_work_edge=work_edge,
                    )
                else:
                    processed = process_image_core(
                        token[1], settings, max_work_edge=work_edge,
                    )
                # Hand PIL image back to UI thread (PhotoImage must be main-thread)
                self.root.after(0, lambda: self._finish_mini_preview(
                    gen, token, processed, max_w, max_h, None,
                ))
            except Exception as e:
                err = str(e)
                self.root.after(0, lambda: self._finish_mini_preview(
                    gen, token, None, max_w, max_h, f"Preview error:\n{err}",
                ))

        threading.Thread(
            target=worker,
            daemon=True,
            name="tuna-mini-preview",
        ).start()

    def _finish_mini_preview(self, gen, token, processed, max_w, max_h, error_message):
        """Apply an async mini-preview result on the UI thread (ignore stale gens)."""
        if gen != self._mini_preview_gen:
            return  # newer selection/settings already in flight
        # Selection / plates may have changed while the worker ran
        if token != self._current_mini_preview_token():
            return

        if error_message:
            self._clear_mini_preview(error_message)
            return
        if processed is None:
            self._clear_mini_preview("Could not process image")
            return

        try:
            # Re-read canvas size in case the panel was resized during processing
            max_w = max(self.mini_preview_canvas.winfo_width() - 8, max_w)
            max_h = max(self.mini_preview_canvas.winfo_height() - 8, max_h)
            display = self._image_for_tk_display(processed, max_w, max_h, fast=True)
            photo = ImageTk.PhotoImage(display)
            self.mini_preview_photo = photo  # prevent GC

            self.mini_preview_canvas.delete('placeholder')
            self.mini_preview_canvas.delete('preview')
            cw = max(self.mini_preview_canvas.winfo_width(), 240)
            ch = max(self.mini_preview_canvas.winfo_height(), 200)
            self._mini_preview_img_id = self.mini_preview_canvas.create_image(
                cw // 2, ch // 2, image=photo, anchor=tk.CENTER, tags='preview',
            )

            w, h = processed.size
            if token[0] == 'alpha':
                self.mini_preview_caption.config(
                    text=f"α recovery  ·  {w}×{h} px",
                )
            else:
                name = os.path.basename(token[1])
                if len(name) > 28:
                    name = name[:25] + "…"
                self.mini_preview_caption.config(text=f"{name}  ·  {w}×{h} px")
        except Exception as e:
            self._clear_mini_preview(f"Preview error:\n{e}")

    def _load_settings(self):
        """Restore last-used preferences (output folder, etc.)."""
        try:
            if not SETTINGS_PATH.is_file():
                return
            with open(SETTINGS_PATH, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception:
            return

        out_dir = (data.get('output_dir') or '').strip()
        if out_dir and os.path.isdir(out_dir):
            self.output_dir_var.set(out_dir)
            self.output_label.config(text=out_dir, style='Success.TLabel')

        if 'fast_png' in data:
            self.fast_png_var.set(bool(data.get('fast_png')))

    def _save_settings(self):
        """Persist preferences for the next session."""
        data = {
            'output_dir': self.output_dir_var.get().strip(),
            'fast_png': bool(self.fast_png_var.get()),
        }
        try:
            with open(SETTINGS_PATH, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            # Non-fatal — editing should still work without settings write access
            print(f"Could not save settings: {e}", file=sys.stderr)

    def update_color_swatch(self):
        hex_col = '#%02x%02x%02x' % self.bg_color
        self.color_canvas.config(bg=hex_col)
        r, g, b = self.bg_color
        self.color_label.config(text=f"RGB ({r}, {g}, {b})")

    def _set_bg_color(self, rgb):
        """Set key color and refresh UI / live preview."""
        self.bg_color = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
        self.update_color_swatch()
        self._schedule_mini_preview()

    def choose_bg_color(self):
        initial = '#%02x%02x%02x' % self.bg_color
        rgb, hexval = colorchooser.askcolor(initialcolor=initial, title="Choose color to make transparent")
        if rgb:
            self._set_bg_color(rgb)

    def pick_color_from_image(self):
        """Eyedropper: click a pixel on the selected image to set the key color."""
        path = self._preview_source_path()
        if not path:
            messagebox.showwarning(
                "No Image",
                "Load and select an image first, then pick a color from it.",
            )
            return

        try:
            with Image.open(path) as im:
                try:
                    im = ImageOps.exif_transpose(im)
                except Exception:
                    pass
                # RGB for sampling; ignore alpha when reading background color
                sample_img = im.convert('RGB')
        except Exception as e:
            messagebox.showerror("Could not open image", f"{os.path.basename(path)}\n{e}")
            return

        c = self.COLORS
        win = tk.Toplevel(self.root)
        win.title(f"Pick key color — {os.path.basename(path)}")
        win.configure(bg=c['bg'])
        win.transient(self.root)
        win.grab_set()

        # Fit large images to a comfortable picker size
        max_w, max_h = 860, 560
        orig_w, orig_h = sample_img.size
        scale = min(max_w / orig_w, max_h / orig_h, 1.0)
        disp_w = max(1, int(orig_w * scale))
        disp_h = max(1, int(orig_h * scale))
        if scale < 1.0:
            display_img = sample_img.resize((disp_w, disp_h), Image.LANCZOS)
        else:
            display_img = sample_img

        # Keep refs on the window so GC does not drop the PhotoImage
        win._picker_photo = ImageTk.PhotoImage(display_img)
        win._sample_rgb = sample_img  # full-res for accurate pixel reads
        win._scale = scale
        win._disp_w = disp_w
        win._disp_h = disp_h

        header = ttk.Frame(win, padding=(14, 12, 14, 6))
        header.pack(fill=tk.X)
        ttk.Label(
            header,
            text="Click anywhere on the image to sample the key color for transparency.",
            style='Muted.TLabel',
        ).pack(anchor=tk.W)

        body = ttk.Frame(win, padding=(14, 4, 14, 8))
        body.pack(fill=tk.BOTH, expand=True)

        canvas = tk.Canvas(
            body,
            width=disp_w,
            height=disp_h,
            bg=c['input_bg'],
            highlightthickness=1,
            highlightbackground=c['border'],
            highlightcolor=c['accent'],
            cursor='crosshair',
            bd=0,
        )
        canvas.pack()
        canvas.create_image(0, 0, image=win._picker_photo, anchor=tk.NW)

        # Live hover + selection feedback
        info_row = ttk.Frame(win, padding=(14, 4, 14, 12))
        info_row.pack(fill=tk.X)

        hover_swatch = tk.Canvas(
            info_row, width=28, height=20, bg='#000000',
            highlightthickness=1, highlightbackground=c['border'], bd=0,
        )
        hover_swatch.pack(side=tk.LEFT, padx=(0, 8))
        hover_label = ttk.Label(info_row, text="Hover to preview RGB", style='Muted.TLabel')
        hover_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Button(info_row, text="Cancel", command=win.destroy,
                   style='Ghost.TButton').pack(side=tk.RIGHT)

        def _canvas_to_image_xy(event):
            x = int(event.x / scale) if scale > 0 else event.x
            y = int(event.y / scale) if scale > 0 else event.y
            x = max(0, min(orig_w - 1, x))
            y = max(0, min(orig_h - 1, y))
            return x, y

        def _pixel_at(event):
            x, y = _canvas_to_image_xy(event)
            return win._sample_rgb.getpixel((x, y))

        def on_motion(event):
            if event.x < 0 or event.y < 0 or event.x >= disp_w or event.y >= disp_h:
                return
            try:
                r, g, b = _pixel_at(event)
            except Exception:
                return
            hover_swatch.config(bg='#%02x%02x%02x' % (r, g, b))
            hover_label.config(text=f"RGB ({r}, {g}, {b})  ·  click to use as key color")

        def on_click(event):
            if event.x < 0 or event.y < 0 or event.x >= disp_w or event.y >= disp_h:
                return
            try:
                r, g, b = _pixel_at(event)
            except Exception as e:
                messagebox.showerror("Sample failed", str(e), parent=win)
                return
            self._set_bg_color((r, g, b))
            # Ensure color-key transparency is on when user samples a background
            if not self.make_transparent_var.get():
                self.make_transparent_var.set(True)
            self.status_var.set(
                f"Key color set to RGB ({r}, {g}, {b}) from {os.path.basename(path)}"
            )
            win.destroy()

        canvas.bind('<Motion>', on_motion)
        canvas.bind('<Button-1>', on_click)

        # Center over main window
        win.update_idletasks()
        try:
            px = self.root.winfo_rootx() + max(0, (self.root.winfo_width() - win.winfo_width()) // 2)
            py = self.root.winfo_rooty() + max(0, (self.root.winfo_height() - win.winfo_height()) // 2)
            win.geometry(f"+{px}+{py}")
        except Exception:
            pass

        win.focus_set()
        canvas.focus_set()

    def change_rotation(self, delta):
        self.rotation = (self.rotation + delta) % 360
        self.rot_label.config(text=f"{self.rotation}°")
        self._schedule_mini_preview()

    def reset_rotation(self):
        self.rotation = 0
        self.rot_label.config(text="0°")
        self._schedule_mini_preview()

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
            # Select last added image for mini preview
            self.listbox.selection_clear(0, tk.END)
            self.listbox.selection_set(tk.END)
            self.listbox.see(tk.END)
        else:
            self.status_var.set(f"{len(self.image_paths)} images loaded (no new images added)")
        self._schedule_mini_preview()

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
                self.listbox.selection_clear(0, tk.END)
                self.listbox.selection_set(tk.END)
                self.listbox.see(tk.END)
            elif files:
                self.status_var.set(f"{len(self.image_paths)} images loaded (no new supported files dropped)")
            self._schedule_mini_preview()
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
        self._schedule_mini_preview()

    def clear_images(self):
        if not self.image_paths:
            return
        self.listbox.delete(0, tk.END)
        self.image_paths.clear()
        # Plates often point at list images that no longer exist
        self.alpha_white_path = None
        self.alpha_black_path = None
        self._refresh_alpha_plate_labels()
        self.status_var.set("Ready — load JPG or PNG images to begin.")
        self._clear_mini_preview("No image loaded")

    def on_list_select(self, event=None):
        # Near-immediate: full-res work is skipped on the mini path, so no long debounce.
        self._schedule_mini_preview(delay_ms=1)

    def get_target_size(self, orig_w, orig_h):
        """Calculate target size based on entries. Returns (w, h) or (orig_w, orig_h)"""
        return _target_size(
            orig_w, orig_h,
            self.resize_w_var.get().strip(),
            self.resize_h_var.get().strip(),
        )

    def _snapshot_batch_settings(self) -> BatchSettings:
        """Freeze current UI options for workers (and preview/process)."""
        return BatchSettings(
            mirror=bool(self.mirror_var.get()),
            make_transparent=bool(self.make_transparent_var.get()),
            protect_interior=bool(self.protect_interior_var.get()),
            bg_color=tuple(int(c) for c in self.bg_color),
            tolerance=int(self.tolerance_var.get()),
            rotation=int(self.rotation) % 360,
            resize_w=self.resize_w_var.get().strip(),
            resize_h=self.resize_h_var.get().strip(),
            fast_png=bool(self.fast_png_var.get()),
        )

    @staticmethod
    def _dilate_bool(mask, iterations=1):
        """4-connected boolean dilation (seals thin outline gaps)."""
        out = mask.astype(bool, copy=True)
        for _ in range(max(int(iterations), 0)):
            m = out.copy()
            out[1:, :] |= m[:-1, :]
            out[:-1, :] |= m[1:, :]
            out[:, 1:] |= m[:, :-1]
            out[:, :-1] |= m[:, 1:]
        return out

    @staticmethod
    def _flood_exterior(traversable):
        """True for pixels reachable from the image border through traversable cells.

        Uses 4-connected flood fill so diagonal-only gaps in an outline are less
        likely to leak the background into enclosed white regions.
        """
        h, w = traversable.shape
        exterior = np.zeros((h, w), dtype=np.uint8)
        q = deque()

        def seed(y, x):
            if traversable[y, x] and not exterior[y, x]:
                exterior[y, x] = 1
                q.append(y * w + x)

        for x in range(w):
            seed(0, x)
            seed(h - 1, x)
        for y in range(1, h - 1):
            seed(y, 0)
            seed(y, w - 1)

        while q:
            i = q.popleft()
            y, x = divmod(i, w)
            if y > 0 and traversable[y - 1, x] and not exterior[y - 1, x]:
                exterior[y - 1, x] = 1
                q.append(i - w)
            if y + 1 < h and traversable[y + 1, x] and not exterior[y + 1, x]:
                exterior[y + 1, x] = 1
                q.append(i + w)
            if x > 0 and traversable[y, x - 1] and not exterior[y, x - 1]:
                exterior[y, x - 1] = 1
                q.append(i - 1)
            if x + 1 < w and traversable[y, x + 1] and not exterior[y, x + 1]:
                exterior[y, x + 1] = 1
                q.append(i + 1)

        return exterior.astype(bool)

    @staticmethod
    def _color_to_alpha_channels(rgb, bg):
        """GIMP-style per-pixel alpha from key color (0..1), plus unmixed RGB."""
        p = rgb
        b = bg.reshape(3)
        denom_hi = np.maximum(255.0 - b, 1e-6)
        denom_lo = np.maximum(b, 1e-6)

        a_ch = np.empty_like(p)
        for c in range(3):
            pc = p[:, :, c]
            bc = b[c]
            higher = (pc - bc) / denom_hi[c]
            lower = (bc - pc) / denom_lo[c]
            a_ch[:, :, c] = np.where(pc > bc, higher, np.where(pc < bc, lower, 0.0))

        alpha = np.clip(np.max(a_ch, axis=2), 0.0, 1.0)
        a_unmix = np.maximum(alpha, 1e-4)[:, :, np.newaxis]
        fg = (rgb - (1.0 - a_unmix) * b.reshape(1, 1, 3)) / a_unmix
        fg = np.clip(fg, 0.0, 255.0)
        return alpha, fg

    @staticmethod
    def _unmix_with_alpha(rgb, bg, alpha):
        """Recover foreground RGB assuming Observed = α·Fg + (1-α)·Bg."""
        a = np.maximum(alpha, 1e-4)[:, :, np.newaxis]
        fg = (rgb - (1.0 - a) * bg.reshape(1, 1, 3)) / a
        return np.clip(fg, 0.0, 255.0)

    @staticmethod
    def make_background_transparent(img, bg_rgb, tolerance, protect_interior=True):
        """Remove a solid key color with soft edges; optionally protect interior fills.

        When protect_interior is True (default UI option):
          1. Treat non-key pixels (outlines / subject) as barriers.
          2. Flood-fill from the image border through key-color regions only.
          3. Make that exterior region transparent — white *inside* a closed outline
             is not connected to the border, so it stays opaque.
          4. On the anti-aliased rim, use Color-to-Alpha coverage + unmix so the
             outline does not keep a milky white halo.

        When protect_interior is False: global color-to-alpha (every near-key pixel
        can become transparent, including interior whites).
        """
        if img.mode != 'RGBA':
            img = img.convert('RGBA')

        arr = np.array(img, dtype=np.float32)  # (H, W, 4)
        rgb = arr[:, :, :3]
        bg = np.array(bg_rgb, dtype=np.float32).reshape(3)
        dist = np.sqrt(np.sum((rgb - bg.reshape(1, 1, 3)) ** 2, axis=2))
        tol = float(max(int(tolerance), 0))

        cta_alpha, fg_cta = JPGtoPNGEditor._color_to_alpha_channels(rgb, bg)

        if protect_interior:
            # --- Outline-aware exterior keying ---
            barrier = dist > max(tol, 0.5)
            seal_iters = 1 if tol <= 40 else 2
            barrier = JPGtoPNGEditor._dilate_bool(barrier, iterations=seal_iters)

            exterior = JPGtoPNGEditor._flood_exterior(~barrier)

            # Pull the cut slightly into anti-aliased fringe (mostly key-colored
            # pixels stuck to the outline). Pure ink cores (high cta_alpha) stay.
            soft_hi = (tol + max(tol * 0.65, 14.0)) if tol > 0 else 14.0
            for _ in range(2):
                halo = JPGtoPNGEditor._dilate_bool(exterior, iterations=1) & ~exterior
                # Absorb weak / milky pixels; leave solid outline ink alone
                absorb = halo & (cta_alpha < 0.88) & (dist < max(soft_hi * 1.35, 40.0))
                # Very light fringe always goes (even if slightly above soft_hi)
                absorb |= halo & (cta_alpha < 0.45)
                exterior = exterior | absorb

            alpha_out = np.ones(dist.shape, dtype=np.float32)
            alpha_out[exterior] = 0.0

            # Remaining rim next to the cut: coverage = Color-to-Alpha (not 1.0).
            # Using max(cta, soft) previously kept fringe too opaque and milky.
            rim = JPGtoPNGEditor._dilate_bool(exterior, iterations=2) & (alpha_out > 0)
            if np.any(rim):
                # True ink coverage on anti-aliased edges
                rim_a = cta_alpha[rim].astype(np.float32)
                # Nudge mid-tones down slightly to kill residual chalk halo
                rim_a = np.power(np.clip(rim_a, 0.0, 1.0), 1.12)
                # Fully transparent if almost no subject coverage
                rim_a = np.where(rim_a < 0.06, 0.0, rim_a)
                alpha_out[rim] = rim_a

            # Choke: any low-coverage pixel still glued to transparency → clear
            low_fringe = (
                JPGtoPNGEditor._dilate_bool(alpha_out < 0.02, iterations=1)
                & (alpha_out > 0)
                & (alpha_out < 0.40)
                & (cta_alpha < 0.55)
            )
            alpha_out[low_fringe] = 0.0

            # Interior (including white enclosed by outlines) stays alpha 1.
        else:
            # --- Global color-to-alpha (no interior protection) ---
            t = float(np.clip(int(tolerance), 0, 100)) / 100.0
            thr_transparent = t * 0.35
            thr_opaque = max(0.55 + (1.0 - t) * 0.35, thr_transparent + 0.08)
            span = max(thr_opaque - thr_transparent, 1e-6)
            alpha_out = np.clip((cta_alpha - thr_transparent) / span, 0.0, 1.0)
            alpha_out = alpha_out * alpha_out * (3.0 - 2.0 * alpha_out)

            if tol > 0:
                soft_hi = tol + max(tol * 0.35, 6.0)
                near = np.clip((dist - tol) / max(soft_hi - tol, 1e-6), 0.0, 1.0)
                alpha_out = alpha_out * near

        # --- Defringe / decontaminate edge colors ---
        # Unmix with output alpha; prefer CTA unmix when it recovers a color farther
        # from the key (stronger removal of milky fringe).
        fg_out = JPGtoPNGEditor._unmix_with_alpha(rgb, bg, alpha_out)
        use_partial = (alpha_out > 1e-6) & (alpha_out < 0.999)
        dist_out = np.linalg.norm(fg_out - bg.reshape(1, 1, 3), axis=2)
        dist_cta = np.linalg.norm(fg_cta - bg.reshape(1, 1, 3), axis=2)
        pick_cta = use_partial & (dist_cta >= dist_out)
        fg_best = np.where(pick_cta[:, :, np.newaxis], fg_cta, fg_out)

        solid = alpha_out >= 1.0 - 1e-5
        empty = alpha_out <= 1e-6
        # Nearly-opaque pixels next to transparency still often hold bg bleed
        near_clear = JPGtoPNGEditor._dilate_bool(alpha_out < 0.05, iterations=2) & (alpha_out >= 0.05)
        decontaminate = (~solid) | near_clear

        out_rgb = np.where(
            empty[:, :, np.newaxis],
            0.0,
            np.where(decontaminate[:, :, np.newaxis], fg_best, rgb),
        )

        # Extra spill choke on rim: assume a bit more background than alpha suggests
        spill = near_clear & (alpha_out > 0.5)
        if np.any(spill):
            boosted = np.clip(alpha_out * 0.82, 0.05, 1.0)
            fg_boost = JPGtoPNGEditor._unmix_with_alpha(rgb, bg, boosted)
            out_rgb = np.where(spill[:, :, np.newaxis], fg_boost, out_rgb)
            alpha_out = np.where(spill, np.minimum(alpha_out, boosted), alpha_out)

        out_rgb = np.where(alpha_out[:, :, np.newaxis] <= 1e-6, 0.0, out_rgb)

        out = np.empty_like(arr)
        out[:, :, :3] = np.clip(out_rgb, 0.0, 255.0)
        out[:, :, 3] = np.clip(alpha_out, 0.0, 1.0) * 255.0
        return Image.fromarray(out.astype(np.uint8), mode='RGBA')

    @staticmethod
    def _has_existing_transparency(im):
        """True if the image already has non-opaque pixels (respect this alpha)."""
        # Palette transparency (before RGBA convert)
        if im.mode == 'P' and 'transparency' in im.info:
            return True
        if im.mode in ('RGBA', 'LA'):
            mn, mx = im.getchannel('A').getextrema()
            return mn < 255
        if im.mode == 'PA':
            return True
        # RGB with simple transparency key (rare for photos)
        if im.mode in ('RGB', 'L') and 'transparency' in im.info:
            return True
        return False

    @staticmethod
    def _normalize_existing_alpha(im):
        """Keep alpha as-is; zero RGB under fully transparent pixels for clean PNGs."""
        if im.mode != 'RGBA':
            im = im.convert('RGBA')
        arr = np.array(im)
        fully_clear = arr[:, :, 3] == 0
        if np.any(fully_clear):
            arr[fully_clear, 0] = 0
            arr[fully_clear, 1] = 0
            arr[fully_clear, 2] = 0
            return Image.fromarray(arr, mode='RGBA')
        return im

    def process_image(self, img_path):
        """Core processing pipeline using current UI settings. Returns PIL Image or None."""
        return process_image_core(img_path, self._snapshot_batch_settings())

    # ------------------------------------------------------------------
    # Dual-plate alpha recovery (white BG + black BG → true transparency)
    # ------------------------------------------------------------------

    def _alpha_plate_display_name(self, path):
        if not path:
            return "(not set)"
        name = os.path.basename(path)
        if len(name) > 28:
            name = name[:25] + "…"
        return name

    def _refresh_alpha_plate_labels(self):
        self.alpha_white_label.config(text=self._alpha_plate_display_name(self.alpha_white_path))
        self.alpha_black_label.config(text=self._alpha_plate_display_name(self.alpha_black_path))
        if self.alpha_white_path and self.alpha_black_path:
            style = 'Success.TLabel'
        else:
            style = 'Muted.TLabel'
        self.alpha_white_label.config(
            style=style if self.alpha_white_path else 'Muted.TLabel',
        )
        self.alpha_black_label.config(
            style=style if self.alpha_black_path else 'Muted.TLabel',
        )
        # Live mini preview switches to α recovery once both plates are set
        self._schedule_mini_preview(delay_ms=50)

    def _set_alpha_plate_path(self, which, path):
        if which == 'white':
            self.alpha_white_path = path
        else:
            self.alpha_black_path = path
        self._refresh_alpha_plate_labels()
        if path:
            self.status_var.set(f"Alpha recovery: {which} plate → {os.path.basename(path)}")

    def _set_alpha_plate_from_selection(self, which):
        """Use the currently selected list image as a dual-plate source."""
        path = self._preview_source_path()
        if not path:
            messagebox.showwarning(
                "No Image",
                "Load and select an image first, then assign it as a plate.",
            )
            return
        self._set_alpha_plate_path(which, path)

    def _browse_alpha_plate(self, which):
        title = (
            "Choose white-background plate"
            if which == 'white'
            else "Choose black-background plate"
        )
        paths = filedialog.askopenfilename(
            title=title,
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG"),
                ("All files", "*.*"),
            ],
        )
        if paths:
            self._set_alpha_plate_path(which, paths)

    def clear_alpha_plates(self):
        self.alpha_white_path = None
        self.alpha_black_path = None
        self._refresh_alpha_plate_labels()
        self.status_var.set("Alpha recovery plates cleared.")

    def _resolve_two_plate_candidates(self):
        """Pick two image paths for content-based plate detection.

        Prefer exactly two loaded images; otherwise use exactly two list selections.
        Returns a list of two paths, or None after showing a message.
        """
        if not self.image_paths:
            messagebox.showwarning("No Images", "Load images into the list first.")
            return None

        if len(self.image_paths) == 2:
            return list(self.image_paths)

        sel = self.listbox.curselection()
        if len(sel) == 2:
            return [self.image_paths[i] for i in sel if 0 <= i < len(self.image_paths)]

        messagebox.showinfo(
            "Need two images",
            "Autodetect compares background brightness between two plate renders.\n\n"
            "• Load exactly two images, or\n"
            "• Select two images in the list (Ctrl+click), then try again.\n\n"
            f"Currently loaded: {len(self.image_paths)}  ·  selected: {len(sel)}",
        )
        return None

    def autodetect_alpha_plates(self):
        """Assign white/black plates by sampling border brightness (any filenames).

        Designed for the common case of two uploaded dual-plate renders with
        arbitrary names. The brighter-background image becomes the white plate.
        """
        pair = self._resolve_two_plate_candidates()
        if not pair or len(pair) != 2:
            return

        path_a, path_b = pair
        try:
            white_path, black_path, w_luma, b_luma = assign_white_black_plates_by_luma(
                path_a, path_b,
            )
        except Exception as e:
            messagebox.showerror(
                "Autodetect failed",
                f"Could not read one of the images:\n{e}",
            )
            return

        delta = abs(w_luma - b_luma)
        if delta < 8:
            messagebox.showwarning(
                "Unclear backgrounds",
                "Both images have nearly the same border brightness "
                f"({w_luma:.0f} vs {b_luma:.0f} on a 0–255 scale).\n\n"
                "They may not be a white/black dual-plate pair. "
                "Assign plates manually with Selected / Browse.",
            )
            return

        if delta < 40:
            # Weak separation — still assign, but warn
            proceed = messagebox.askyesno(
                "Weak background contrast",
                "Background brightness difference is modest "
                f"({w_luma:.0f} vs {b_luma:.0f}).\n\n"
                f"Proposed white plate:\n  {os.path.basename(white_path)}\n"
                f"Proposed black plate:\n  {os.path.basename(black_path)}\n\n"
                "Use this assignment?",
            )
            if not proceed:
                return

        self.alpha_white_path = white_path
        self.alpha_black_path = black_path
        self._refresh_alpha_plate_labels()
        self.status_var.set(
            f"Autodetected plates — white: {os.path.basename(white_path)} "
            f"(bg≈{w_luma:.0f})  ·  black: {os.path.basename(black_path)} "
            f"(bg≈{b_luma:.0f})"
        )

    def auto_pair_alpha_plates(self):
        """Match list images by filename tags (e.g. logo_white.png + logo_black.png).

        Uses the first complete pair found. If a single base has multiple matches,
        the first white/black hit for that base wins.
        """
        if not self.image_paths:
            messagebox.showwarning("No Images", "Load images into the list first.")
            return

        whites = {}
        blacks = {}
        for path in self.image_paths:
            stem = Path(path).stem
            base, plate = _alpha_plate_base(stem)
            if plate == 'white' and base not in whites:
                whites[base] = path
            elif plate == 'black' and base not in blacks:
                blacks[base] = path

        pairs = [(b, whites[b], blacks[b]) for b in whites if b in blacks]
        if not pairs:
            # Fall back to content-based detection when exactly two images are loaded
            if len(self.image_paths) == 2:
                self.autodetect_alpha_plates()
                return
            messagebox.showinfo(
                "No pairs found",
                "Could not match white/black plates by filename.\n\n"
                "Name pairs like:\n"
                "  logo_white.png + logo_black.png\n"
                "  icon-on-white.jpg + icon-on-black.jpg\n"
                "  art_wbg.png + art_bbg.png\n\n"
                "Or use Autodetect BG when two images are loaded, "
                "or assign plates manually with Selected / Browse.",
            )
            return

        # Prefer a pair whose base matches the current selection, else first pair
        preferred = None
        sel_path = self._preview_source_path()
        if sel_path:
            sel_base, _ = _alpha_plate_base(Path(sel_path).stem)
            for base, w_path, b_path in pairs:
                if base == sel_base:
                    preferred = (base, w_path, b_path)
                    break
        if preferred is None:
            preferred = pairs[0]

        base, w_path, b_path = preferred
        self.alpha_white_path = w_path
        self.alpha_black_path = b_path
        self._refresh_alpha_plate_labels()

        extra = f" ({len(pairs)} pairs in list)" if len(pairs) > 1 else ""
        self.status_var.set(
            f"Paired “{base}” white + black plates{extra}. "
            "Use Preview recovery or Recover alpha & save PNG."
        )
        if len(pairs) > 1:
            messagebox.showinfo(
                "Multiple pairs",
                f"Found {len(pairs)} white/black pairs in the list.\n"
                f"Loaded “{base}” for single recovery / preview.\n\n"
                "Use “Recover alpha & save PNG” for this pair, or "
                "“Save all paired plates” to batch-convert every pair.",
            )

    def _require_alpha_plates(self):
        """Validate plate paths; return (white_path, black_path) or None after warning."""
        if not self.alpha_white_path or not self.alpha_black_path:
            messagebox.showwarning(
                "Plates required",
                "Set both a white-background and a black-background image first.\n\n"
                "Use Selected (from the list), Browse, or Auto-pair from list.",
            )
            return None
        if not os.path.isfile(self.alpha_white_path):
            messagebox.showerror(
                "Missing file",
                f"White plate not found:\n{self.alpha_white_path}",
            )
            return None
        if not os.path.isfile(self.alpha_black_path):
            messagebox.showerror(
                "Missing file",
                f"Black plate not found:\n{self.alpha_black_path}",
            )
            return None
        return self.alpha_white_path, self.alpha_black_path

    def _run_alpha_recovery(self):
        """Run dual-plate recovery with current geometry settings. Returns PIL Image or None."""
        plates = self._require_alpha_plates()
        if not plates:
            return None
        white_path, black_path = plates
        settings = self._snapshot_batch_settings()
        return process_alpha_recovery_pair(white_path, black_path, settings)

    def show_alpha_recovery_preview(self):
        """Side-by-side: white plate | black plate | recovered RGBA on checkerboard."""
        plates = self._require_alpha_plates()
        if not plates:
            return
        white_path, black_path = plates

        recovered = self._run_alpha_recovery()
        if recovered is None:
            messagebox.showerror(
                "Recovery failed",
                "Could not recover alpha from the selected plates.\n"
                "Check that both images open correctly and are the same composition.",
            )
            return

        c = self.COLORS
        win = tk.Toplevel(self.root)
        win.title(
            f"Alpha recovery — {os.path.basename(white_path)} + "
            f"{os.path.basename(black_path)}"
        )
        win.geometry("1100x580")
        win.minsize(800, 420)
        win.configure(bg=c['bg'])
        win.transient(self.root)

        try:
            with Image.open(white_path) as w_im:
                try:
                    w_im = ImageOps.exif_transpose(w_im)
                except Exception:
                    pass
                white_disp = w_im.convert('RGBA').copy()
            with Image.open(black_path) as b_im:
                try:
                    b_im = ImageOps.exif_transpose(b_im)
                except Exception:
                    pass
                black_disp = b_im.convert('RGBA').copy()

            MAX = 300
            w_fit = self._image_for_tk_display(white_disp, MAX, MAX)
            b_fit = self._image_for_tk_display(black_disp, MAX, MAX)
            r_fit = self._image_for_tk_display(recovered, MAX, MAX)

            self.preview_images['alpha_w'] = ImageTk.PhotoImage(w_fit)
            self.preview_images['alpha_b'] = ImageTk.PhotoImage(b_fit)
            self.preview_images['alpha_r'] = ImageTk.PhotoImage(r_fit)

            container = ttk.Frame(win, padding=16)
            container.pack(fill=tk.BOTH, expand=True)

            panels = ttk.Frame(container)
            panels.pack(fill=tk.BOTH, expand=True)

            left = ttk.LabelFrame(
                panels,
                text=f"  White BG  ·  {white_disp.size[0]}×{white_disp.size[1]}  ",
                padding=8,
            )
            left.pack(side=tk.LEFT, padx=(0, 8), fill=tk.BOTH, expand=True)
            ttk.Label(left, image=self.preview_images['alpha_w'], style='Surface.TLabel').pack()

            mid = ttk.LabelFrame(
                panels,
                text=f"  Black BG  ·  {black_disp.size[0]}×{black_disp.size[1]}  ",
                padding=8,
            )
            mid.pack(side=tk.LEFT, padx=(0, 8), fill=tk.BOTH, expand=True)
            ttk.Label(mid, image=self.preview_images['alpha_b'], style='Surface.TLabel').pack()

            right = ttk.LabelFrame(
                panels,
                text=f"  Recovered α  ·  {recovered.size[0]}×{recovered.size[1]}  ",
                padding=8,
            )
            right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            ttk.Label(right, image=self.preview_images['alpha_r'], style='Surface.TLabel').pack()

            # Quick alpha stats
            alpha_arr = np.asarray(recovered.split()[-1], dtype=np.float32)
            mean_a = float(np.mean(alpha_arr) / 255.0)
            pct_clear = float(np.mean(alpha_arr < 2) * 100.0)
            pct_solid = float(np.mean(alpha_arr > 253) * 100.0)

            footer = ttk.Frame(container)
            footer.pack(fill=tk.X, pady=(14, 0))
            ttk.Label(
                footer,
                text=(
                    f"Mean α {mean_a:.2f}  ·  "
                    f"{pct_clear:.0f}% fully clear  ·  "
                    f"{pct_solid:.0f}% fully solid  ·  "
                    f"geometry: mirror "
                    f"{'on' if self.mirror_var.get() else 'off'}, "
                    f"rot {self.rotation}°"
                ),
                style='Muted.TLabel',
            ).pack(side=tk.LEFT)
            ttk.Button(
                footer, text="Save PNG…", command=lambda: (win.destroy(), self.save_alpha_recovery()),
                style='Accent.TButton',
            ).pack(side=tk.RIGHT, padx=(8, 0))
            ttk.Button(footer, text="Close", command=win.destroy,
                       style='Ghost.TButton').pack(side=tk.RIGHT)
        except Exception as e:
            win.destroy()
            messagebox.showerror("Preview Failed", str(e))

    def save_alpha_recovery(self):
        """Recover alpha from current plates and write one PNG to the output folder."""
        plates = self._require_alpha_plates()
        if not plates:
            return
        white_path, black_path = plates

        out_dir = self.output_dir_var.get().strip()
        if not out_dir:
            messagebox.showwarning(
                "Output Folder Required",
                "Please choose an output folder before saving.",
            )
            return
        if not os.path.isdir(out_dir):
            try:
                os.makedirs(out_dir, exist_ok=True)
            except Exception as e:
                messagebox.showerror("Folder Error", f"Could not create output folder:\n{e}")
                return

        recovered = self._run_alpha_recovery()
        if recovered is None:
            messagebox.showerror(
                "Recovery failed",
                "Could not recover alpha from the selected plates.",
            )
            return

        # Output name from shared base if tags match, else white stem + _alpha
        w_stem = Path(white_path).stem
        b_stem = Path(black_path).stem
        w_base, w_plate = _alpha_plate_base(w_stem)
        b_base, b_plate = _alpha_plate_base(b_stem)
        if w_plate == 'white' and b_plate == 'black' and w_base == b_base and w_base:
            base_name = w_base
        else:
            base_name = f"{w_stem}_alpha"

        self._save_settings()
        reserved = set()
        out_path = _unique_out_path(out_dir, base_name, reserved)

        settings = self._snapshot_batch_settings()
        try:
            if settings.fast_png:
                recovered.save(out_path, format='PNG', optimize=False, compress_level=1)
            else:
                recovered.save(out_path, format='PNG', optimize=True)
        except Exception as e:
            messagebox.showerror("Save failed", str(e))
            return

        self.status_var.set(f"Alpha recovered → {os.path.basename(out_path)}")
        messagebox.showinfo(
            "Alpha recovery saved",
            f"True transparency recovered and saved:\n{out_path}",
        )

    def save_all_alpha_pairs(self):
        """Batch-recover every auto-detected white/black pair in the image list."""
        if self._batch_running:
            return

        if not self.image_paths:
            messagebox.showwarning("No Images", "Load images into the list first.")
            return

        whites = {}
        blacks = {}
        for path in self.image_paths:
            stem = Path(path).stem
            base, plate = _alpha_plate_base(stem)
            if plate == 'white' and base not in whites:
                whites[base] = path
            elif plate == 'black' and base not in blacks:
                blacks[base] = path

        pairs = [(b, whites[b], blacks[b]) for b in sorted(whites) if b in blacks]
        if not pairs:
            messagebox.showinfo(
                "No pairs found",
                "No white/black filename pairs detected in the list.\n\n"
                "Use names like logo_white.png + logo_black.png.",
            )
            return

        out_dir = self.output_dir_var.get().strip()
        if not out_dir:
            messagebox.showwarning(
                "Output Folder Required",
                "Please choose an output folder before converting.",
            )
            return
        if not os.path.isdir(out_dir):
            try:
                os.makedirs(out_dir, exist_ok=True)
            except Exception as e:
                messagebox.showerror("Folder Error", f"Could not create output folder:\n{e}")
                return

        self._save_settings()
        settings = self._snapshot_batch_settings()
        settings_dict = asdict(settings)
        settings_dict['bg_color'] = tuple(settings.bg_color)

        reserved = set()
        jobs = []
        for base, w_path, b_path in pairs:
            out_name = base if base else Path(w_path).stem + "_alpha"
            out_path = _unique_out_path(out_dir, out_name, reserved)
            jobs.append((w_path, b_path, out_path, settings_dict))

        total = len(jobs)
        workers = _batch_worker_count(total)
        mode = "fast PNG" if settings.fast_png else "optimized PNG"

        self._batch_running = True
        self._batch_ctx = {
            'total': total,
            'done': 0,
            'success': 0,
            'failed': [],
            'out_dir': out_dir,
            'workers': workers,
        }

        while True:
            try:
                self._batch_queue.get_nowait()
            except Empty:
                break

        self.progress['maximum'] = total
        self.progress['value'] = 0
        self.convert_btn.config(state=tk.DISABLED)
        self.status_var.set(
            f"Alpha recovery batch — {total} pair(s), {workers} worker(s), {mode}…"
        )
        self.root.update_idletasks()

        thread = threading.Thread(
            target=self._batch_alpha_thread_main,
            args=(jobs, workers),
            daemon=True,
            name="tuna-alpha-batch",
        )
        thread.start()
        self._poll_batch_queue()

    def _batch_alpha_thread_main(self, jobs, workers):
        """Run dual-plate process pool off the UI thread."""
        try:
            if len(jobs) == 1:
                result = _batch_alpha_worker(jobs[0])
                self._batch_queue.put(('progress', result))
                self._batch_queue.put(('done', None))
                return

            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(_batch_alpha_worker, job) for job in jobs]
                for fut in as_completed(futures):
                    try:
                        result = fut.result()
                    except Exception as e:
                        result = {'ok': False, 'name': '?', 'error': str(e)}
                    self._batch_queue.put(('progress', result))
            self._batch_queue.put(('done', None))
        except Exception as e:
            self._batch_queue.put(('error', str(e)))

    def show_preview(self):
        if not self.image_paths:
            messagebox.showwarning("No Images", "Please load at least one JPG or PNG image first.")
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

        c = self.COLORS
        win = tk.Toplevel(self.root)
        win.title(f"Preview — {os.path.basename(path)}")
        win.geometry("960x560")
        win.minsize(720, 420)
        win.configure(bg=c['bg'])
        win.transient(self.root)

        try:
            orig = Image.open(path)
            try:
                orig = ImageOps.exif_transpose(orig)
            except Exception:
                pass
            orig = orig.convert('RGBA')

            MAX = 420
            orig_fit = self._image_for_tk_display(orig, MAX, MAX)
            proc_fit = self._image_for_tk_display(processed, MAX, MAX)

            self.preview_images['orig'] = ImageTk.PhotoImage(orig_fit)
            self.preview_images['proc'] = ImageTk.PhotoImage(proc_fit)

            container = ttk.Frame(win, padding=16)
            container.pack(fill=tk.BOTH, expand=True)

            panels = ttk.Frame(container)
            panels.pack(fill=tk.BOTH, expand=True)

            left = ttk.LabelFrame(panels, text=f"  Original  ·  {orig.size[0]}×{orig.size[1]} px  ", padding=10)
            left.pack(side=tk.LEFT, padx=(0, 10), fill=tk.BOTH, expand=True)
            ttk.Label(left, image=self.preview_images['orig'], style='Surface.TLabel').pack(padx=4, pady=4)

            right = ttk.LabelFrame(panels, text=f"  Edited  ·  {processed.size[0]}×{processed.size[1]} px  ", padding=10)
            right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            ttk.Label(right, image=self.preview_images['proc'], style='Surface.TLabel').pack(padx=4, pady=4)

            mirror_txt = "on" if self.mirror_var.get() else "off"
            src_has_alpha = False
            try:
                with Image.open(path) as _src:
                    src_has_alpha = self._has_existing_transparency(_src)
            except Exception:
                pass
            if src_has_alpha:
                trans_txt = "kept existing PNG alpha"
            elif self.make_transparent_var.get():
                interior = "protect interior" if self.protect_interior_var.get() else "global key"
                trans_txt = f"transparent ({interior})"
            else:
                trans_txt = "transparent bg off"
            footer = ttk.Frame(container)
            footer.pack(fill=tk.X, pady=(14, 0))
            ttk.Label(
                footer,
                text=f"Mirror {mirror_txt}  ·  Rotation {self.rotation}°  ·  {trans_txt}",
                style='Muted.TLabel',
            ).pack(side=tk.LEFT)
            ttk.Button(footer, text="Close", command=win.destroy,
                       style='Ghost.TButton').pack(side=tk.RIGHT)

        except Exception as e:
            win.destroy()
            messagebox.showerror("Preview Failed", str(e))

    def choose_output_dir(self):
        initial = self.output_dir_var.get().strip()
        if not initial or not os.path.isdir(initial):
            initial = None
        directory = filedialog.askdirectory(
            title="Choose folder to save converted PNG files",
            initialdir=initial,
        )
        if directory:
            self.output_dir_var.set(directory)
            self.output_label.config(text=directory, style='Success.TLabel')
            self._save_settings()

    def save_all(self):
        if self._batch_running:
            return

        if not self.image_paths:
            messagebox.showwarning("No Images", "Load some JPG or PNG images first.")
            return

        out_dir = self.output_dir_var.get().strip()
        if not out_dir:
            messagebox.showwarning(
                "Output Folder Required",
                "Please choose an output folder before converting.",
            )
            return

        if not os.path.isdir(out_dir):
            try:
                os.makedirs(out_dir, exist_ok=True)
            except Exception as e:
                messagebox.showerror("Folder Error", f"Could not create output folder:\n{e}")
                return

        # Remember folder / PNG mode even if user restored them without re-picking
        self._save_settings()

        settings = self._snapshot_batch_settings()
        settings_dict = asdict(settings)
        # asdict may leave bg_color as list after JSON-like conversion; keep tuple for clarity
        settings_dict['bg_color'] = tuple(settings.bg_color)

        reserved = set()
        jobs = []
        for path in self.image_paths:
            base_name = Path(path).stem
            out_path = _unique_out_path(out_dir, base_name, reserved)
            jobs.append((path, out_path, settings_dict))

        total = len(jobs)
        workers = _batch_worker_count(total)
        mode = "fast PNG" if settings.fast_png else "optimized PNG"

        self._batch_running = True
        self._batch_ctx = {
            'total': total,
            'done': 0,
            'success': 0,
            'failed': [],
            'out_dir': out_dir,
            'workers': workers,
        }

        # Drain any stale queue events
        while True:
            try:
                self._batch_queue.get_nowait()
            except Empty:
                break

        self.progress['maximum'] = total
        self.progress['value'] = 0
        self.convert_btn.config(state=tk.DISABLED)
        self.status_var.set(f"Starting batch — {workers} worker(s), {mode}…")
        self.root.update_idletasks()

        thread = threading.Thread(
            target=self._batch_thread_main,
            args=(jobs, workers),
            daemon=True,
            name="tuna-batch-convert",
        )
        thread.start()
        self._poll_batch_queue()

    def _batch_thread_main(self, jobs, workers):
        """Run process pool off the UI thread; push progress events to the queue."""
        try:
            # Single image: skip process spawn overhead
            if len(jobs) == 1:
                result = _batch_worker(jobs[0])
                self._batch_queue.put(('progress', result))
                self._batch_queue.put(('done', None))
                return

            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [executor.submit(_batch_worker, job) for job in jobs]
                for fut in as_completed(futures):
                    try:
                        result = fut.result()
                    except Exception as e:
                        result = {'ok': False, 'name': '?', 'error': str(e)}
                    self._batch_queue.put(('progress', result))
            self._batch_queue.put(('done', None))
        except Exception as e:
            self._batch_queue.put(('error', str(e)))

    def _poll_batch_queue(self):
        """Apply batch progress on the UI thread."""
        try:
            while True:
                try:
                    item = self._batch_queue.get_nowait()
                except Empty:
                    break

                kind = item[0]
                if kind == 'progress':
                    result = item[1]
                    ctx = self._batch_ctx
                    ctx['done'] += 1
                    if result.get('ok'):
                        ctx['success'] += 1
                    else:
                        name = result.get('name') or 'unknown'
                        err = result.get('error')
                        ctx['failed'].append(f"{name} ({err})" if err else name)
                    self.progress['value'] = ctx['done']
                    self.status_var.set(
                        f"Processing {ctx['done']} of {ctx['total']}… "
                        f"({ctx['workers']} cores)"
                    )
                elif kind == 'done':
                    self._finish_batch()
                    return
                elif kind == 'error':
                    self._finish_batch(fatal_error=item[1])
                    return
        except Exception as e:
            self._finish_batch(fatal_error=str(e))
            return

        if self._batch_running:
            self._batch_after_id = self.root.after(50, self._poll_batch_queue)

    def _finish_batch(self, fatal_error=None):
        """Reset UI and show completion dialog after a batch run."""
        self._batch_running = False
        if self._batch_after_id is not None:
            try:
                self.root.after_cancel(self._batch_after_id)
            except Exception:
                pass
            self._batch_after_id = None

        ctx = getattr(self, '_batch_ctx', None) or {}
        total = int(ctx.get('total') or 0)
        success_count = int(ctx.get('success') or 0)
        failed = list(ctx.get('failed') or [])
        out_dir = ctx.get('out_dir') or ''

        self.progress['value'] = 0
        self.convert_btn.config(state=tk.NORMAL)

        if fatal_error:
            messagebox.showerror(
                "Batch Failed",
                f"Conversion stopped with an error:\n{fatal_error}",
            )
            self.status_var.set("Batch failed.")
            return

        if success_count == total and total > 0:
            msg = f"✅ Success! All {total} images converted and saved to:\n{out_dir}"
            messagebox.showinfo("Batch Conversion Complete", msg)
        else:
            msg = (
                f"Converted {success_count} of {total} images.\n\nFailed files:\n"
                + "\n".join(failed[:8])
            )
            if len(failed) > 8:
                msg += f"\n... and {len(failed) - 8} more."
            messagebox.showwarning("Partial Success", msg)

        self.status_var.set(
            f"Done. {success_count}/{total} PNG files saved to output folder."
        )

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
