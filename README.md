# Image Editor & Batch Converter (JPG + PNG)

A simple, self-contained desktop GUI tool for editing and batch converting images (JPG ↔ PNG) with optional edits:
- **Drag & drop** support for JPG and PNG files (or use the Load button)
- Load & edit both JPG and PNG files
- Resize (exact dimensions or maintain aspect ratio)
- Horizontal mirror / flip
- Rotate in 90° increments
- One-click background removal to transparent (color keying with adjustable tolerance) — works great on JPGs (converts them to PNG) and on existing PNGs too
- **Alpha recovery (dual plate)**: recover true per-pixel transparency from a white-background and black-background version of the same graphic
- Live side-by-side preview before saving

All output is saved as high-quality PNG.

## Requirements

- Python 3.8+
- `pip install pillow numpy`
- For **drag & drop** (highly recommended on Windows): `pip install tkinterdnd2`

Tkinter comes built-in with most Python installations (including Windows official installer).

## How to Run

```bash
python image_editor.py
```

On first run it will check for Pillow and NumPy.

## Usage

1. **Drag & drop** JPG or PNG files onto the list area, **or** click **Load JPG/PNG Images (Multi-select)**.
2. Adjust settings on the middle/right panels:
   - **Resize**: enter Width and/or Height in pixels.
     - Both filled → stretch to exact size
     - Only one filled → scale the other dimension to keep aspect ratio
     - Blank → keep original size
   - **Mirror Horizontally** checkbox
   - **Rotation** buttons (+90° / -90° / Reset)
   - **Make background transparent** + **Pick from image** (eyedropper on the selected photo) or Custom color dialog + tolerance slider (higher = removes more similar shades). This works on both JPGs and PNGs.
3. Click **Preview Changes on Selected / First Image** to see a live before/after comparison (exact output shown).
4. Choose **Output Folder**.
5. Click the big **CONVERT & SAVE ALL AS PNG** button.
6. All images are processed with the *same* settings and saved as `.png` (with `_1`, `_2`... suffixes if name conflicts occur).

**Note:** PNG inputs keep their format (transparency is either preserved or updated by the color-key tool). JPGs are converted to PNG.

## Notes

- The transparent background feature uses simple RGB color distance (not AI). Works best on photos with relatively uniform/solid backgrounds (e.g. white, light gray, green screen). For complex backgrounds consider dedicated AI tools like remove.bg or Photoshop.
- Processing happens in memory; very large batches (50+ high-res photos) may take a minute or two.
- Output is always PNG (even if transparency is disabled).
- EXIF orientation is automatically corrected where possible.

## Tips for Best Transparent Results

- Use **Pick from image** to click the background on your selected photo and set the key color.
- Start with Tolerance ~20-40 and increase until unwanted background disappears without eating into the subject.
- Preview often — the preview uses the exact same pipeline as the final save.

## Alpha Recovery (White + Black Plates)

If you can export (or photograph) the **same** graphic twice — once on pure white and once on pure black — Tuna can solve for the true alpha of every pixel, including soft anti-aliased edges. This is more accurate than color-keying when both plates exist.

1. Load both images (or use Browse under **Alpha recovery**).
2. Assign **White BG** and **Black BG**:
   - **Autodetect BG** — samples border/corner brightness (any filenames; works with exactly two loaded images, or two selected in the list)
   - **Auto-pair name** — matches tags like `logo_white.png` + `logo_black.png`
   - or **Selected** / **Browse** manually
3. **Preview recovery** to inspect white | black | recovered α.
4. **Recover alpha & save PNG** (one pair) or **Save all paired plates** (every matched pair in the list).

Supported name tags (case-insensitive): `_white` / `_black`, `-white` / `-black`, `_on_white` / `_on_black`, `_wbg` / `_bbg`, and similar variants.

Plates should be the same size and pixel-aligned. Resize / mirror / rotate from the main settings are applied **after** recovery; color-key settings are ignored for this path.

## File Structure

- `image_editor.py` — the complete application (single file, ~530 lines)

Built with ❤️ using Tkinter + Pillow + NumPy for Stephen Thomas.

---

If you want enhancements (per-image settings, crop tool, batch different sizes, WebP output, drag-and-drop, theming, or export presets), just let me know and we can iterate!