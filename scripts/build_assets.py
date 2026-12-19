"""Build APRL lab high-resolution print, vector (.ai/.svg/.pdf), digital, and ZIP download suite."""

from __future__ import annotations

import math
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.graphics import renderPDF
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as rl_canvas
import vtracer

ROOT = Path(r"C:\Users\gsk\.gemini\antigravity\scratch\aprl-goods-briefing")
ASSETS = ROOT / "assets"
DL = ROOT / "downloads"
VEC_DIR = DL / "vector"
PNG_DIR = DL / "print_png"
DIG_DIR = DL / "digital"
EMOJI_DIR = DIG_DIR / "emojis"
BUNDLE_DIR = DL / "bundles"
QA_DIR = Path(r"C:\Users\gsk\.gemini\antigravity\brain\93612fdc-0b3c-49af-9835-07af762f6388\scratch")

for d in (VEC_DIR, PNG_DIR, DIG_DIR, EMOJI_DIR, BUNDLE_DIR, QA_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Brand palette
ORANGE = "#FF7A1A"
ORANGE_LIGHT = "#FFA142"
BLUE = "#1E7CF8"
BLUE_LIGHT = "#4DA3FF"
YELLOW = "#FFC93C"
PINK = "#F44E77"
NAVY = "#1B223C"
OUTLINE = "#141824"
CUT_MAGENTA = "#EC008C"

# Register crisp TTF font for PDF/AI lockups
FONT_BOLD_PATH = r"C:\Windows\Fonts\segoeuib.ttf"
if not Path(FONT_BOLD_PATH).exists():
    FONT_BOLD_PATH = r"C:\Windows\Fonts\arialbd.ttf"
pdfmetrics.registerFont(TTFont("APRLBold", FONT_BOLD_PATH))


def hex_to_rgb01(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def hex_to_rgba255(h: str, a: int = 255) -> tuple[int, int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a)


# ---------------------------------------------------------------------------
# 1. Background Removal (border flood-fill + anti-aliased alpha edge)
# ---------------------------------------------------------------------------
def remove_white_bg_flood(
    img_rgb: np.ndarray,
    dist_thresh: float = 28.0,
    soft_band: float = 18.0,
    bg_ref: tuple[int, int, int] | None = None,
    erode_px: int = 0,
    keep_drop_shadow: bool = False,
) -> np.ndarray:
    """Remove exterior white/off-white background while keeping interior highlights."""
    h, w, _ = img_rgb.shape
    fimg = img_rgb.astype(np.float32)

    if bg_ref is None:
        # Median of image corners
        corners = np.concatenate(
            [
                fimg[:12, :12].reshape(-1, 3),
                fimg[:12, -12:].reshape(-1, 3),
                fimg[-12:, :12].reshape(-1, 3),
                fimg[-12:, -12:].reshape(-1, 3),
            ],
            axis=0,
        )
        ref = np.median(corners, axis=0)
    else:
        ref = np.array(bg_ref, dtype=np.float32)

    dist = np.linalg.norm(fimg - ref, axis=2)

    # Candidate background pixels: close to corner white/cream OR very bright low-sat
    maxc = fimg.max(axis=2)
    minc = fimg.min(axis=2)
    sat = maxc - minc
    if keep_drop_shadow:
        cand = ((dist < dist_thresh) | ((maxc > 235) & (sat < 14))).astype(np.uint8)
    else:
        cand = ((dist < dist_thresh) | ((maxc > 240) & (sat < 18))).astype(np.uint8)

    # Flood-fill from all border pixels so enclosed interior whites are preserved
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    ext = np.zeros((h, w), np.uint8)
    for x in range(w):
        if cand[0, x] and not ext[0, x]:
            cv2.floodFill(cand.copy(), ff_mask, (x, 0), 2)
        if cand[h - 1, x] and not ext[h - 1, x]:
            cv2.floodFill(cand.copy(), ff_mask, (x, h - 1), 2)
    for y in range(h):
        if cand[y, 0] and not ext[y, 0]:
            cv2.floodFill(cand.copy(), ff_mask, (0, y), 2)
        if cand[y, w - 1] and not ext[y, w - 1]:
            cv2.floodFill(cand.copy(), ff_mask, (w - 1, y), 2)

    ext = (ff_mask[1:-1, 1:-1] > 0).astype(np.uint8)

    # Close tiny speckles inside exterior mask only if fully isolated
    alpha = (1 - ext).astype(np.float32)

    # Soft feather on immediate exterior boundary band for smooth anti-aliased edges
    edge_band = cv2.dilate(ext, np.ones((5, 5), np.uint8)) & (1 - ext)
    soft_alpha = np.clip((dist - (dist_thresh - 10.0)) / max(soft_band, 1.0), 0.0, 1.0)
    alpha = np.where(edge_band > 0, np.minimum(alpha, soft_alpha), alpha)

    if erode_px > 0:
        a8 = (alpha * 255).astype(np.uint8)
        a8 = cv2.erode(a8, np.ones((erode_px * 2 + 1, erode_px * 2 + 1), np.uint8))
        alpha = a8.astype(np.float32) / 255.0

    # Slight anti-alias smoothing
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0.7)
    alpha = np.clip(alpha, 0.0, 1.0)

    # Decontaminate white fringe on semi-transparent edge pixels
    out_rgb = fimg.copy()
    semi = (alpha > 0.05) & (alpha < 0.96)
    a_safe = np.maximum(alpha, 0.25)[..., None]
    unmatted = (fimg - (1.0 - alpha[..., None]) * ref) / a_safe
    out_rgb = np.where(semi[..., None], np.clip(unmatted, 0, 255), out_rgb)

    rgba = np.dstack([out_rgb.astype(np.uint8), (alpha * 255).astype(np.uint8)])
    return rgba


def trim_and_pad_square(rgba: np.ndarray, out_size: int = 3000, pad_ratio: float = 0.06) -> Image.Image:
    ys, xs = np.where(rgba[:, :, 3] > 10)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    crop = Image.fromarray(rgba[y0:y1, x0:x1], mode="RGBA")
    cw, ch = crop.size
    inner = int(out_size * (1.0 - 2.0 * pad_ratio))
    scale = min(inner / cw, inner / ch)
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    crop = crop.resize((nw, nh), Image.Resampling.LANCZOS)
    # Gentle sharpen on RGB channels only while preserving alpha
    r, g, b, a = crop.split()
    rgb = Image.merge("RGB", (r, g, b)).filter(ImageFilter.UnsharpMask(radius=1.0, percent=55, threshold=3))
    r2, g2, b2 = rgb.split()
    crop = Image.merge("RGBA", (r2, g2, b2, a))
    canvas = Image.new("RGBA", (out_size, out_size), (0, 0, 0, 0))
    canvas.paste(crop, ((out_size - nw) // 2, (out_size - nh) // 2), crop)
    return canvas


def build_logo_300dpi_pngs() -> tuple[np.ndarray, np.ndarray]:
    print("[1/6] Building 300 DPI transparent logo PNGs...")
    # 2D Logo (textured off-white paper bg -> slightly generous tolerance)
    im2 = np.array(Image.open(ASSETS / "logo_2d.jpg").convert("RGB"))
    # Clean gray-paper background around 2D logo
    rgba2 = remove_white_bg_flood(im2, dist_thresh=42.0, soft_band=20.0)
    # Drop any tiny isolated paper speckles (< 80 px)
    num, labels, stats, _ = cv2.connectedComponentsWithStats((rgba2[:, :, 3] > 20).astype(np.uint8))
    clean = np.zeros_like(rgba2[:, :, 3])
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= 120:
            clean[labels == i] = rgba2[:, :, 3][labels == i]
    rgba2[:, :, 3] = clean
    out2 = trim_and_pad_square(rgba2, out_size=3000, pad_ratio=0.05)
    out2.save(PNG_DIR / "aprl_logo_2d_transparent_300dpi.png", dpi=(300, 300), optimize=True)

    # 3D Logo (pure white backdrop with soft pastel blue/peach outer glows -> clean aggressively from border only)
    im3 = np.array(Image.open(ASSETS / "logo_3d.jpg").convert("RGB"))
    h3, w3, _ = im3.shape
    f3 = im3.astype(np.float32)
    maxc3 = f3.max(axis=2)
    minc3 = f3.min(axis=2)
    sat3 = maxc3 - minc3
    # Exterior pastel cloud / shadow around 3D logo is very bright (maxc > 215) & low-to-mid saturation (sat < 48)
    cand3 = (((maxc3 > 216) & (sat3 < 52)) | ((maxc3 > 235) & (sat3 < 65))).astype(np.uint8)
    ff3 = np.zeros((h3 + 2, w3 + 2), np.uint8)
    for x in range(w3):
        if cand3[0, x] and ff3[1, x + 1] == 0:
            cv2.floodFill(cand3.copy(), ff3, (x, 0), 2)
        if cand3[h3 - 1, x] and ff3[h3, x + 1] == 0:
            cv2.floodFill(cand3.copy(), ff3, (x, h3 - 1), 2)
    for y in range(h3):
        if cand3[y, 0] and ff3[y + 1, 1] == 0:
            cv2.floodFill(cand3.copy(), ff3, (0, y), 2)
        if cand3[y, w3 - 1] and ff3[y + 1, w3] == 0:
            cv2.floodFill(cand3.copy(), ff3, (w3 - 1, y), 2)
    ext3 = (ff3[1:-1, 1:-1] > 0).astype(np.uint8)
    # Also remove pale background inside the pink O ring & A counter-hole if pure white
    hole_cand3 = ((maxc3 > 232) & (sat3 < 30)).astype(np.uint8)
    # Protect robot glowing eyes (warm yellow high saturation already excluded by sat < 30)
    num_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(hole_cand3)
    for hi in range(1, num_h):
        # Remove only sizeable enclosed background holes (ring center / A triangle / sparkles gap)
        if st_h[hi, cv2.CC_STAT_AREA] >= 350:
            ext3[lbl_h == hi] = 1
    # Clean crisp anti-aliased edge
    a3 = (1 - ext3).astype(np.float32)
    # Slightly erode 1px to kill remaining pale pastel rim halo on dark backgrounds
    a3_u8 = cv2.erode((a3 * 255).astype(np.uint8), np.ones((3, 3), np.uint8))
    a3_f = cv2.GaussianBlur(a3_u8.astype(np.float32) / 255.0, (3, 3), 0.7)
    # Drop tiny isolated dust specks
    num3, labels3, stats3, _ = cv2.connectedComponentsWithStats((a3_f > 0.15).astype(np.uint8))
    clean3 = np.zeros_like(a3_f)
    for i in range(1, num3):
        if stats3[i, cv2.CC_STAT_AREA] >= 80:
            clean3[labels3 == i] = a3_f[labels3 == i]
    # Decontaminate white fringe on semi-transparent boundary pixels
    ref3 = np.array([255.0, 255.0, 255.0], dtype=np.float32)
    semi3 = (clean3 > 0.04) & (clean3 < 0.96)
    a3_safe = np.maximum(clean3, 0.30)[..., None]
    out3_rgb = np.where(semi3[..., None], np.clip((f3 - (1.0 - clean3[..., None]) * ref3) / a3_safe, 0, 255), f3)
    rgba3 = np.dstack([out3_rgb.astype(np.uint8), np.clip(clean3 * 255, 0, 255).astype(np.uint8)])
    out3 = trim_and_pad_square(rgba3, out_size=3000, pad_ratio=0.05)
    out3.save(PNG_DIR / "aprl_logo_3d_transparent_300dpi.png", dpi=(300, 300), optimize=True)

    return np.array(out2), np.array(out3)


# ---------------------------------------------------------------------------
# 2. Pure Geometric Bezier Vectors (Robot Head, Mono, Lockups, Sub-Icons)
# ---------------------------------------------------------------------------
def draw_robot_head_rl(c: rl_canvas.Canvas, cx: float, cy: float, size: float, mode: str = "color") -> None:
    """Draw exact APRL robot head centered at (cx, cy) fitting roughly in size x size.

    mode: "color" | "mono_black" | "mono_white"
    """
    s = size / 240.0
    c.saveState()
    c.translate(cx, cy)
    c.scale(s, s)
    # Center visual mass slightly lower so antenna stays balanced inside box
    c.translate(0, -14)

    def set_fill(hex_c: str):
        c.setFillColorRGB(*hex_to_rgb01(hex_c))

    def set_stroke(hex_c: str, lw: float):
        c.setStrokeColorRGB(*hex_to_rgb01(hex_c))
        c.setLineWidth(lw)
        c.setLineJoin(1)
        c.setLineCap(1)

    if mode == "color":
        # 1. Antenna stem
        set_fill(ORANGE)
        set_stroke(OUTLINE, 9)
        c.roundRect(-7, 50, 14, 42, 6, stroke=1, fill=1)

        # 2. Antenna ball
        set_fill(YELLOW)
        set_stroke(OUTLINE, 9)
        c.circle(0, 96, 17, stroke=1, fill=1)
        # subtle highlight dot
        c.saveState()
        c.setFillColorRGB(1, 0.96, 0.72)
        c.circle(-5, 101, 4.8, stroke=0, fill=1)
        c.restoreState()

        # 3. Single Cobalt-Blue LEFT Ear piece (never on right side!)
        set_fill(BLUE)
        set_stroke(OUTLINE, 9)
        c.roundRect(-102, -28, 34, 62, 16, stroke=1, fill=1)
        # subtle highlight pill on ear
        c.saveState()
        c.setFillColorRGB(*hex_to_rgb01(BLUE_LIGHT))
        c.roundRect(-94, -10, 9, 28, 4.5, stroke=0, fill=1)
        c.restoreState()

        # 4. Main Orange Rounded Rectangular Head
        set_fill(ORANGE)
        set_stroke(OUTLINE, 9)
        c.roundRect(-80, -56, 160, 118, 36, stroke=1, fill=1)
        # subtle top specular band
        c.saveState()
        c.setFillColorRGB(*hex_to_rgb01(ORANGE_LIGHT))
        c.roundRect(-58, 42, 116, 11, 5.5, stroke=0, fill=1)
        c.restoreState()

        # 5. Yellow Visor Outer Rim
        set_fill(YELLOW)
        set_stroke(OUTLINE, 7)
        c.roundRect(-58, -36, 116, 78, 22, stroke=1, fill=1)

        # 6. Dark Navy Visor Screen
        set_fill(NAVY)
        c.roundRect(-45, -23, 90, 52, 14, stroke=0, fill=1)

        # 7. Two Glowing Yellow Vertical Pill Eyes
        set_fill(YELLOW)
        c.roundRect(-27, -11, 14, 28, 7, stroke=0, fill=1)
        c.roundRect(13, -11, 14, 28, 7, stroke=0, fill=1)
    else:
        fg = "#111319" if mode == "mono_black" else "#FFFFFF"
        bg = "#FFFFFF" if mode == "mono_black" else "#111319"
        # Clean knockout silhouette for engraving / laser / silkscreen
        set_fill(fg)
        # Antenna stem + ball
        c.roundRect(-9, 46, 18, 44, 7, stroke=0, fill=1)
        c.circle(0, 96, 20, stroke=0, fill=1)
        # Single left ear
        c.roundRect(-106, -32, 38, 70, 18, stroke=0, fill=1)
        # Main head
        c.roundRect(-83, -59, 166, 124, 38, stroke=0, fill=1)
        # Inner cutout visor (transparent in SVG; white/dark knockout in PDF/AI)
        set_fill(bg)
        c.roundRect(-51, -28, 102, 62, 17, stroke=0, fill=1)
        # Two vertical pill eyes in fg color
        set_fill(fg)
        c.roundRect(-28, -12, 15, 30, 7.5, stroke=0, fill=1)
        c.roundRect(13, -12, 15, 30, 7.5, stroke=0, fill=1)

    c.restoreState()


def robot_head_svg(size: int = 512, mode: str = "color") -> str:
    """Return crisp standalone SVG markup matching draw_robot_head_rl."""
    if mode == "color":
        inner = f"""
  <g transform="translate(256,280) scale(1.92)">
    <g transform="scale(1,-1)">
      <rect x="-7" y="50" width="14" height="42" rx="6" fill="{ORANGE}" stroke="{OUTLINE}" stroke-width="9" stroke-linejoin="round"/>
      <circle cx="0" cy="96" r="17" fill="{YELLOW}" stroke="{OUTLINE}" stroke-width="9"/>
      <circle cx="-5" cy="101" r="4.8" fill="#FFF5B8"/>
      <rect x="-102" y="-28" width="34" height="62" rx="16" fill="{BLUE}" stroke="{OUTLINE}" stroke-width="9" stroke-linejoin="round"/>
      <rect x="-94" y="-10" width="9" height="28" rx="4.5" fill="{BLUE_LIGHT}"/>
      <rect x="-80" y="-56" width="160" height="118" rx="36" fill="{ORANGE}" stroke="{OUTLINE}" stroke-width="9" stroke-linejoin="round"/>
      <rect x="-58" y="42" width="116" height="11" rx="5.5" fill="{ORANGE_LIGHT}"/>
      <rect x="-58" y="-36" width="116" height="78" rx="22" fill="{YELLOW}" stroke="{OUTLINE}" stroke-width="7" stroke-linejoin="round"/>
      <rect x="-45" y="-23" width="90" height="52" rx="14" fill="{NAVY}"/>
      <rect x="-27" y="-11" width="14" height="28" rx="7" fill="{YELLOW}"/>
      <rect x="13" y="-11" width="14" height="28" rx="7" fill="{YELLOW}"/>
    </g>
  </g>"""
    else:
        fg = "#111319" if mode == "mono_black" else "#FFFFFF"
        # Use SVG mask for TRUE transparent visor cutout in mono silhouettes
        inner = f"""
  <defs>
    <mask id="visor-cutout">
      <rect x="-250" y="-250" width="500" height="500" fill="white"/>
      <rect x="-51" y="-28" width="102" height="62" rx="17" fill="black"/>
    </mask>
  </defs>
  <g transform="translate(256,280) scale(1.92)">
    <g transform="scale(1,-1)">
      <g mask="url(#visor-cutout)">
        <rect x="-9" y="46" width="18" height="44" rx="7" fill="{fg}"/>
        <circle cx="0" cy="96" r="20" fill="{fg}"/>
        <rect x="-106" y="-32" width="38" height="70" rx="18" fill="{fg}"/>
        <rect x="-83" y="-59" width="166" height="124" rx="38" fill="{fg}"/>
      </g>
      <rect x="-28" y="-12" width="15" height="30" rx="7.5" fill="{fg}"/>
      <rect x="13" y="-12" width="15" height="30" rx="7.5" fill="{fg}"/>
    </g>
  </g>"""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 512 512">
  <title>APRL Robot Head Symbol ({mode})</title>{inner}
</svg>
"""


def write_robot_symbol_files():
    print("[2/6] Building pure geometric vector files (.ai/.svg/.pdf)...")
    for stem, mode in [
        ("aprl_robot_head_symbol", "color"),
        ("aprl_robot_head_mono_black", "mono_black"),
        ("aprl_robot_head_mono_white", "mono_white"),
    ]:
        (VEC_DIR / f"{stem}.svg").write_text(robot_head_svg(512, mode), encoding="utf-8")
        # ReportLab vector PDF & AI
        exts = (".pdf", ".ai") if mode == "color" else (".ai",)
        for ext in exts:
            p = VEC_DIR / f"{stem}{ext}"
            c = rl_canvas.Canvas(str(p), pagesize=(100 * mm, 100 * mm))
            c.setTitle(f"APRL Robot Head Symbol ({mode})")
            if mode == "mono_white":
                c.setFillColorRGB(*hex_to_rgb01(NAVY))
                c.rect(0, 0, 100 * mm, 100 * mm, stroke=0, fill=1)
            draw_robot_head_rl(c, 50 * mm, 50 * mm, 82 * mm, mode=mode)
            c.showPage()
            c.save()

    # Render 3000x3000 300DPI transparent PNG directly from SVG using PyMuPDF (transparent!)
    doc = fitz.open(stream=robot_head_svg(1024, "color").encode("utf-8"), filetype="svg")
    pix = doc[0].get_pixmap(matrix=fitz.Matrix(3000 / doc[0].rect.width, 3000 / doc[0].rect.height), alpha=True)
    im_sym = Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)
    im_sym.save(PNG_DIR / "aprl_robot_head_symbol_300dpi.png", dpi=(300, 300), optimize=True)

    # Wordmark lockups (.ai, .svg, .pdf) — dual artboard (Page 1: light, Page 2: dark)
    for ext in (".pdf", ".ai"):
        p = VEC_DIR / f"aprl_wordmark_lockup{ext}"
        c = rl_canvas.Canvas(str(p), pagesize=(160 * mm, 50 * mm))
        c.setTitle("APRL Wordmark Lockup (Light & Dark)")
        # Page 1: Light background (APRL + APRL LAB)
        draw_robot_head_rl(c, 27 * mm, 26 * mm, 36 * mm, mode="color")
        c.setFillColorRGB(*hex_to_rgb01(NAVY))
        c.setFont("APRLBold", 46)
        c.drawString(50 * mm, 19 * mm, "APRL")
        c.setFillColorRGB(*hex_to_rgb01(BLUE))
        c.setFont("APRLBold", 24)
        c.drawString(118 * mm, 19 * mm, "LAB")
        c.showPage()
        # Page 2: Dark Navy background
        c.setFillColorRGB(*hex_to_rgb01(NAVY))
        c.rect(0, 0, 160 * mm, 50 * mm, stroke=0, fill=1)
        draw_robot_head_rl(c, 27 * mm, 26 * mm, 36 * mm, mode="color")
        c.setFillColorRGB(1, 1, 1)
        c.setFont("APRLBold", 46)
        c.drawString(50 * mm, 19 * mm, "APRL")
        c.setFillColorRGB(*hex_to_rgb01(YELLOW))
        c.setFont("APRLBold", 24)
        c.drawString(118 * mm, 19 * mm, "LAB")
        c.showPage()
        c.save()

    # Standalone SVG lockup (light version)
    lockup_svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="500" viewBox="0 0 1600 500">
  <title>APRL LAB Wordmark Lockup</title>
  <g transform="translate(260,268) scale(1.62)">
    <g transform="scale(1,-1)">
      <rect x="-7" y="50" width="14" height="42" rx="6" fill="{ORANGE}" stroke="{OUTLINE}" stroke-width="9" stroke-linejoin="round"/>
      <circle cx="0" cy="96" r="17" fill="{YELLOW}" stroke="{OUTLINE}" stroke-width="9"/>
      <circle cx="-5" cy="101" r="4.8" fill="#FFF5B8"/>
      <rect x="-102" y="-28" width="34" height="62" rx="16" fill="{BLUE}" stroke="{OUTLINE}" stroke-width="9" stroke-linejoin="round"/>
      <rect x="-94" y="-10" width="9" height="28" rx="4.5" fill="{BLUE_LIGHT}"/>
      <rect x="-80" y="-56" width="160" height="118" rx="36" fill="{ORANGE}" stroke="{OUTLINE}" stroke-width="9" stroke-linejoin="round"/>
      <rect x="-58" y="42" width="116" height="11" rx="5.5" fill="{ORANGE_LIGHT}"/>
      <rect x="-58" y="-36" width="116" height="78" rx="22" fill="{YELLOW}" stroke="{OUTLINE}" stroke-width="7" stroke-linejoin="round"/>
      <rect x="-45" y="-23" width="90" height="52" rx="14" fill="{NAVY}"/>
      <rect x="-27" y="-11" width="14" height="28" rx="7" fill="{YELLOW}"/>
      <rect x="13" y="-11" width="14" height="28" rx="7" fill="{YELLOW}"/>
    </g>
  </g>
  <text x="505" y="330" font-family="Segoe UI, Arial, sans-serif" font-weight="800" font-size="255" fill="{NAVY}" letter-spacing="-4">APRL</text>
  <text x="1215" y="330" font-family="Segoe UI, Arial, sans-serif" font-weight="800" font-size="140" fill="{BLUE}" letter-spacing="4">LAB</text>
</svg>
"""
    (VEC_DIR / "aprl_wordmark_lockup.svg").write_text(lockup_svg, encoding="utf-8")

    # 300 DPI Transparent Lockup PNGs (Light & Dark)
    for variant, text_rgb, lab_rgb, fname in [
        ("light", NAVY, BLUE, "aprl_lockup_light_300dpi.png"),
        ("dark", "#FFFFFF", YELLOW, "aprl_lockup_dark_300dpi.png"),
    ]:
        svg_txt = lockup_svg.replace(f'fill="{NAVY}" letter-spacing="-4"', f'fill="{text_rgb}" letter-spacing="-4"').replace(
            f'fill="{BLUE}" letter-spacing="4"', f'fill="{lab_rgb}" letter-spacing="4"'
        )
        doc_l = fitz.open(stream=svg_txt.encode("utf-8"), filetype="svg")
        pix_l = doc_l[0].get_pixmap(matrix=fitz.Matrix(3200 / doc_l[0].rect.width, 1000 / doc_l[0].rect.height), alpha=True)
        Image.frombytes("RGBA", (pix_l.width, pix_l.height), pix_l.samples).save(
            PNG_DIR / fname, dpi=(300, 300), optimize=True
        )

    # Sub-icons (+, O, sparkles) vector SVG & AI
    sub_svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="900" height="320" viewBox="0 0 900 320">
  <title>APRL Sub Brand Icons</title>
  <!-- Cobalt Blue Plus -->
  <g transform="translate(150,160) rotate(-10)">
    <rect x="-26" y="-82" width="52" height="164" rx="26" fill="{BLUE}" stroke="{OUTLINE}" stroke-width="10"/>
    <rect x="-82" y="-26" width="164" height="52" rx="26" fill="{BLUE}" stroke="{OUTLINE}" stroke-width="10"/>
    <rect x="-18" y="-74" width="36" height="148" rx="18" fill="{BLUE}"/>
    <rect x="-74" y="-18" width="148" height="36" rx="18" fill="{BLUE}"/>
  </g>
  <!-- Pop Pink O Ring -->
  <g transform="translate(430,160)">
    <circle cx="0" cy="0" r="68" fill="none" stroke="{OUTLINE}" stroke-width="46"/>
    <circle cx="0" cy="0" r="68" fill="none" stroke="{PINK}" stroke-width="28"/>
  </g>
  <!-- 4-Point Yellow Sparkle -->
  <g transform="translate(690,145)">
    <path d="M0,-76 Q6,-6 76,0 Q6,6 0,76 Q-6,6 -76,0 Q-6,-6 0,-76 Z" fill="{YELLOW}" stroke="{OUTLINE}" stroke-width="8" stroke-linejoin="round"/>
  </g>
  <!-- Mini Blue Sparkle -->
  <g transform="translate(805,215)">
    <path d="M0,-42 Q4,-4 42,0 Q4,4 0,42 Q-4,4 -42,0 Q-4,-4 0,-42 Z" fill="{BLUE_LIGHT}" stroke="{OUTLINE}" stroke-width="6" stroke-linejoin="round"/>
  </g>
  <!-- Small Dots -->
  <circle cx="590" cy="235" r="14" fill="{ORANGE}" stroke="{OUTLINE}" stroke-width="5"/>
  <circle cx="575" cy="90" r="11" fill="{BLUE}" stroke="{OUTLINE}" stroke-width="4"/>
  <circle cx="290" cy="255" r="11" fill="{PINK}" stroke="{OUTLINE}" stroke-width="4"/>
</svg>
"""
    (VEC_DIR / "aprl_sub_icons.svg").write_text(sub_svg, encoding="utf-8")

    # Also emit pure ReportLab AI for sub-icons
    c = rl_canvas.Canvas(str(VEC_DIR / "aprl_sub_icons.ai"), pagesize=(180 * mm, 64 * mm))
    c.setTitle("APRL Sub Brand Icons")
    # Blue Plus
    c.saveState()
    c.translate(30 * mm, 32 * mm)
    c.rotate(10)
    c.setStrokeColorRGB(*hex_to_rgb01(OUTLINE))
    c.setLineWidth(2.2)
    c.setFillColorRGB(*hex_to_rgb01(BLUE))
    c.roundRect(-5 * mm, -16 * mm, 10 * mm, 32 * mm, 5 * mm, stroke=1, fill=1)
    c.roundRect(-16 * mm, -5 * mm, 32 * mm, 10 * mm, 5 * mm, stroke=1, fill=1)
    c.roundRect(-3.8 * mm, -14.8 * mm, 7.6 * mm, 29.6 * mm, 3.8 * mm, stroke=0, fill=1)
    c.roundRect(-14.8 * mm, -3.8 * mm, 29.6 * mm, 7.6 * mm, 3.8 * mm, stroke=0, fill=1)
    c.restoreState()
    # Pink O Ring
    c.saveState()
    c.translate(86 * mm, 32 * mm)
    c.setFillColorRGB(0, 0, 0, alpha=0)
    c.setStrokeColorRGB(*hex_to_rgb01(OUTLINE))
    c.setLineWidth(9.2 * mm)
    c.circle(0, 0, 13.6 * mm, stroke=1, fill=0)
    c.setStrokeColorRGB(*hex_to_rgb01(PINK))
    c.setLineWidth(5.6 * mm)
    c.circle(0, 0, 13.6 * mm, stroke=1, fill=0)
    c.restoreState()
    # Sparkle
    def draw_sparkle(sx: float, sy: float, rad: float, fill_hex: str):
        c.saveState()
        c.translate(sx, sy)
        p = c.beginPath()
        k = rad * 0.12
        p.moveTo(0, rad)
        p.curveTo(k, k, k, k, rad, 0)
        p.curveTo(k, -k, k, -k, 0, -rad)
        p.curveTo(-k, -k, -k, -k, -rad, 0)
        p.curveTo(-k, k, -k, k, 0, rad)
        p.close()
        c.setFillColorRGB(*hex_to_rgb01(fill_hex))
        c.setStrokeColorRGB(*hex_to_rgb01(OUTLINE))
        c.setLineWidth(1.6)
        c.drawPath(p, stroke=1, fill=1)
        c.restoreState()

    draw_sparkle(138 * mm, 35 * mm, 15 * mm, YELLOW)
    draw_sparkle(161 * mm, 21 * mm, 8.5 * mm, BLUE_LIGHT)
    c.showPage()
    c.save()


# ---------------------------------------------------------------------------
# 3. Color-Vectorize 2D Logo via vtracer & Emit Pure Vector .SVG / .AI / .PDF
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _parse_translate(transform: str | None) -> tuple[float, float]:
    if not transform:
        return 0.0, 0.0
    m = re.search(r"translate\(\s*([-+0-9.eE]+)(?:[\s,]+([-+0-9.eE]+))?\s*\)", transform)
    if not m:
        return 0.0, 0.0
    tx = float(m.group(1))
    ty = float(m.group(2)) if m.group(2) else 0.0
    return tx, ty


def _svg_path_to_rl(d: str, rl_path, tx: float, ty: float, vb_h: float, scale: float, ox: float, oy: float):
    tokens = _TOKEN_RE.findall(d)
    i = 0
    cmd = None
    cx = cy = 0.0
    sx = sy = 0.0
    prev_cpx = prev_cpy = 0.0
    prev_cmd = None

    def pt(x: float, y: float) -> tuple[float, float]:
        return (ox + (x + tx) * scale, oy + (vb_h - (y + ty)) * scale)

    while i < len(tokens):
        t = tokens[i]
        if t.isalpha():
            cmd = t
            i += 1
        if cmd in ("M", "m"):
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            if cmd == "m":
                cx += x
                cy += y
            else:
                cx, cy = x, y
            rl_path.moveTo(*pt(cx, cy))
            sx, sy = cx, cy
            prev_cmd = cmd
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            if cmd == "l":
                cx += x
                cy += y
            else:
                cx, cy = x, y
            rl_path.lineTo(*pt(cx, cy))
            prev_cmd = cmd
        elif cmd in ("H", "h"):
            x = float(tokens[i])
            i += 1
            cx = cx + x if cmd == "h" else x
            rl_path.lineTo(*pt(cx, cy))
            prev_cmd = cmd
        elif cmd in ("V", "v"):
            y = float(tokens[i])
            i += 1
            cy = cy + y if cmd == "v" else y
            rl_path.lineTo(*pt(cx, cy))
            prev_cmd = cmd
        elif cmd in ("C", "c"):
            x1, y1, x2, y2, x, y = map(float, tokens[i : i + 6])
            i += 6
            if cmd == "c":
                x1 += cx; y1 += cy; x2 += cx; y2 += cy; x += cx; y += cy
            rl_path.curveTo(*pt(x1, y1), *pt(x2, y2), *pt(x, y))
            prev_cpx, prev_cpy = x2, y2
            cx, cy = x, y
            prev_cmd = cmd
        elif cmd in ("S", "s"):
            x2, y2, x, y = map(float, tokens[i : i + 4])
            i += 4
            if prev_cmd in ("C", "c", "S", "s"):
                x1, y1 = 2 * cx - prev_cpx, 2 * cy - prev_cpy
            else:
                x1, y1 = cx, cy
            if cmd == "s":
                x2 += cx; y2 += cy; x += cx; y += cy
            rl_path.curveTo(*pt(x1, y1), *pt(x2, y2), *pt(x, y))
            prev_cpx, prev_cpy = x2, y2
            cx, cy = x, y
            prev_cmd = cmd
        elif cmd in ("Q", "q"):
            qx, qy, x, y = map(float, tokens[i : i + 4])
            i += 4
            if cmd == "q":
                qx += cx; qy += cy; x += cx; y += cy
            c1x = cx + (2.0 / 3.0) * (qx - cx)
            c1y = cy + (2.0 / 3.0) * (qy - cy)
            c2x = x + (2.0 / 3.0) * (qx - x)
            c2y = y + (2.0 / 3.0) * (qy - y)
            rl_path.curveTo(*pt(c1x, c1y), *pt(c2x, c2y), *pt(x, y))
            prev_cpx, prev_cpy = qx, qy
            cx, cy = x, y
            prev_cmd = cmd
        elif cmd in ("Z", "z"):
            rl_path.close()
            cx, cy = sx, sy
            prev_cmd = cmd
        else:
            i += 1


def build_2d_vector_and_diecuts(rgba2: np.ndarray, rgba3: np.ndarray):
    print("[3/6] Color-vectorizing 2D logo (vtracer) and generating Die-Cut CutContour files...")
    # Downscale slightly to 1200x1200 for ultra-clean smooth splines without paper micro-noise
    im2_small = Image.fromarray(rgba2, mode="RGBA").resize((1200, 1200), Image.Resampling.LANCZOS)
    arr2 = np.array(im2_small)
    # Use clean binary-ish alpha cutoff for vtracer
    tmp_rgba = arr2.copy()
    tmp_rgba[:, :, 3] = np.where(tmp_rgba[:, :, 3] > 90, 255, 0)
    tmp_png = QA_DIR / "_tmp_logo2d_trace_in.png"
    Image.fromarray(tmp_rgba, mode="RGBA").save(tmp_png)

    cfg = vtracer.Config(
        clustering="color-cluster",
        hierarchical="stacked",
        mode="spline",
        filter_speckle=10,
        color_precision=6,
        layer_difference=18,
        corner_threshold=55,
        length_threshold=4.5,
        splice_threshold=45,
        path_precision=2,
    )
    svg_path = VEC_DIR / "aprl_logo_2d_vector.svg"
    vtracer.convert_file(str(tmp_png), str(svg_path), config=cfg)

    # Parse traced SVG and export matching pure-vector PDF & AI via ReportLab
    tree = ET.parse(svg_path)
    root = tree.getroot()
    vb_w, vb_h = 1200.0, 1200.0
    if "width" in root.attrib and "height" in root.attrib:
        vb_w = float(re.sub(r"[^0-9.]", "", root.attrib["width"]))
        vb_h = float(re.sub(r"[^0-9.]", "", root.attrib["height"]))
    elif "viewBox" in root.attrib:
        parts = root.attrib["viewBox"].split()
        vb_w, vb_h = float(parts[2]), float(parts[3])

    for ext in (".pdf", ".ai"):
        out_p = VEC_DIR / f"aprl_logo_2d_vector{ext}"
        page = 100 * mm
        pad = 6 * mm
        scale = (page - 2 * pad) / max(vb_w, vb_h)
        ox = (page - vb_w * scale) / 2.0
        oy = (page - vb_h * scale) / 2.0
        c = rl_canvas.Canvas(str(out_p), pagesize=(page, page))
        c.setTitle("APRL 2D Illustration Logo (Editable Vector)")
        for elem in root.iter():
            if elem.tag.endswith("path"):
                d = elem.attrib.get("d", "")
                fill = elem.attrib.get("fill", "").strip()
                if not d or not fill.startswith("#") or len(fill) < 7:
                    continue
                tx, ty = _parse_translate(elem.attrib.get("transform"))
                rp = c.beginPath()
                _svg_path_to_rl(d, rp, tx, ty, vb_h, scale, ox, oy)
                r, g, b = hex_to_rgb01(fill[:7])
                c.setFillColorRGB(r, g, b)
                c.drawPath(rp, stroke=0, fill=1, fillMode=0)  # even-odd fill matches SVG
        c.showPage()
        c.save()

    # Build 100mm x 100mm Die-Cut CutContour (.ai / .pdf) for both 2D & 3D logos
    def write_diecut_file(png_path: Path, rgba_arr: np.ndarray, stem: str, title: str, dilate_px: int = 38):
        h, w = rgba_arr.shape[:2]
        # Work at 1000px for super smooth contour dilation
        mask = cv2.resize((rgba_arr[:, :, 3] > 28).astype(np.uint8) * 255, (1000, 1000), interpolation=cv2.INTER_AREA)
        _, mask = cv2.threshold(mask, 60, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        dil = cv2.dilate(mask, kernel)
        # Fill small internal gaps in die-cut sticker outline
        close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
        dil = cv2.morphologyEx(dil, cv2.MORPH_CLOSE, close_k)
        dil = cv2.GaussianBlur(dil, (17, 17), 5.0)
        _, dil = cv2.threshold(dil, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        # Keep contours representing major sticker body (ignore stray specks)
        contours = [cnt for cnt in contours if cv2.contourArea(cnt) > 1500]

        page = 100 * mm
        art = 86 * mm
        offset = (page - art) / 2.0
        scale = art / 1000.0

        # Save an optimized 1500x1500 (~440 DPI at 86mm) PNG for lean, razor-sharp AI/PDF embedding
        opt_png = QA_DIR / f"_tmp_{stem}_embed.png"
        Image.open(png_path).convert("RGBA").resize((1500, 1500), Image.Resampling.LANCZOS).save(opt_png, optimize=True)

        for ext in (".pdf", ".ai"):
            c = rl_canvas.Canvas(str(VEC_DIR / f"{stem}{ext}"), pagesize=(page, page))
            c.setTitle(title)
            # Layer 1: 440 DPI transparent artwork
            c.drawImage(str(opt_png), offset, offset, width=art, height=art, mask="auto")
            # Layer 2: Magenta CutContour vector path (0.5pt so easily visible in Illustrator)
            c.setStrokeColorRGB(*hex_to_rgb01(CUT_MAGENTA))
            c.setLineWidth(0.6)
            for cnt in contours:
                approx = cv2.approxPolyDP(cnt, 2.2, True)
                pts = [(offset + float(p[0][0]) * scale, offset + (1000.0 - float(p[0][1])) * scale) for p in approx]
                if len(pts) < 3:
                    continue
                # Smooth closed Catmull-Rom -> cubic Bezier path
                path = c.beginPath()
                n = len(pts)
                path.moveTo(*pts[0])
                for j in range(n):
                    p0 = pts[(j - 1) % n]
                    p1 = pts[j]
                    p2 = pts[(j + 1) % n]
                    p3 = pts[(j + 2) % n]
                    c1x = p1[0] + (p2[0] - p0[0]) / 6.0
                    c1y = p1[1] + (p2[1] - p0[1]) / 6.0
                    c2x = p2[0] - (p3[0] - p1[0]) / 6.0
                    c2y = p2[1] - (p3[1] - p1[1]) / 6.0
                    path.curveTo(c1x, c1y, c2x, c2y, p2[0], p2[1])
                path.close()
                c.drawPath(path, stroke=1, fill=0)
            c.showPage()
            c.save()

    write_diecut_file(
        PNG_DIR / "aprl_logo_2d_transparent_300dpi.png",
        rgba2,
        "aprl_logo_2d_diecut",
        "APRL 2D Logo Die-Cut (CutContour #EC008C, 100x100mm)",
        dilate_px=34,
    )
    write_diecut_file(
        PNG_DIR / "aprl_logo_3d_transparent_300dpi.png",
        rgba3,
        "aprl_logo_3d_diecut",
        "APRL 3D Logo Die-Cut (CutContour #EC008C, 100x100mm)",
        dilate_px=32,
    )


# ---------------------------------------------------------------------------
# 4. Digital Assets (4K Wallpaper, FHD Zoom BG, 9 Transparent Slack Emojis)
# ---------------------------------------------------------------------------
def build_digital_assets():
    print("[4/6] Building 4K Wallpaper, FHD Zoom BG, and 9 transparent Slack emojis...")
    logo3d = Image.open(PNG_DIR / "aprl_logo_3d_transparent_300dpi.png").convert("RGBA")
    lockup_light = Image.open(PNG_DIR / "aprl_lockup_light_300dpi.png").convert("RGBA")

    # 4K Desktop Wallpaper (3840x2160)
    W, H = 3840, 2160
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Deep navy gradient base
    base = np.zeros((H, W, 3), dtype=np.float32)
    t = np.clip((yy / H) * 0.75 + (xx / W) * 0.25, 0, 1)
    c_top = np.array([15, 22, 46], dtype=np.float32)
    c_bot = np.array([25, 36, 70], dtype=np.float32)
    base = c_top * (1 - t[..., None]) + c_bot * t[..., None]

    # Ambient radial glows (blue left, orange right)
    d_blue = np.sqrt(((xx - W * 0.28) / (W * 0.34)) ** 2 + ((yy - H * 0.48) / (H * 0.50)) ** 2)
    d_orange = np.sqrt(((xx - W * 0.72) / (W * 0.30)) ** 2 + ((yy - H * 0.52) / (H * 0.46)) ** 2)
    glow_b = np.exp(-(d_blue ** 2) * 1.8)[..., None] * np.array([30, 124, 248], dtype=np.float32) * 0.28
    glow_o = np.exp(-(d_orange ** 2) * 1.9)[..., None] * np.array([255, 122, 26], dtype=np.float32) * 0.22
    base = np.clip(base + glow_b + glow_o, 0, 255).astype(np.uint8)

    wp = Image.fromarray(base, mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    # Subtle tech grid
    step = 160
    for gx in range(0, W, step):
        od.line([(gx, 0), (gx, H)], fill=(255, 255, 255, 12), width=2)
    for gy in range(0, H, step):
        od.line([(0, gy), (W, gy)], fill=(255, 255, 255, 12), width=2)
    # Subtle diagonal accent streaks
    od.line([(0, H * 0.86), (W * 0.44, H * 0.14)], fill=(255, 122, 26, 55), width=4)
    od.line([(W * 0.56, H * 0.96), (W, H * 0.22)], fill=(30, 124, 248, 60), width=4)
    wp = Image.alpha_composite(wp, overlay)

    # Center 3D APRL logo with soft shadow glow
    lsize = 1320
    l3_res = logo3d.resize((lsize, lsize), Image.Resampling.LANCZOS)
    px, py = (W - lsize) // 2, (H - lsize) // 2 - 40
    # Soft glow behind logo
    l_alpha = l3_res.split()[3]
    glow_mask = l_alpha.filter(ImageFilter.GaussianBlur(42))
    glow_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    glow_fill = Image.new("RGBA", (lsize, lsize), (30, 124, 248, 85))
    glow_layer.paste(glow_fill, (px, py), glow_mask)
    wp = Image.alpha_composite(wp, glow_layer)
    wp.paste(l3_res, (px, py), l3_res)

    # Subtle bottom caption
    wd = ImageDraw.Draw(wp)
    try:
        fnt_sub = ImageFont.truetype(FONT_BOLD_PATH, 38)
    except Exception:
        fnt_sub = ImageFont.load_default()
    cap = "APRL LAB"
    bbox = wd.textbbox((0, 0), cap, font=fnt_sub)
    tw = bbox[2] - bbox[0]
    wd.text(((W - tw) // 2, H - 150), cap, font=fnt_sub, fill=(210, 220, 242, 165))
    wp.convert("RGB").save(DIG_DIR / "APRL_wallpaper_4K_3840x2160.png", optimize=True)

    # FHD Zoom / Google Meet Virtual Background (1920x1080)
    ZW, ZH = 1920, 1080
    zy, zx = np.mgrid[0:ZH, 0:ZW].astype(np.float32)
    zt = np.clip((zx / ZW) * 0.55 + (zy / ZH) * 0.45, 0, 1)
    z_top = np.array([250, 250, 248], dtype=np.float32)
    z_bot = np.array([232, 238, 248], dtype=np.float32)
    zbg = (z_top * (1 - zt[..., None]) + z_bot * zt[..., None]).astype(np.uint8)
    zb = Image.fromarray(zbg, mode="RGB").convert("RGBA")

    # Subtle architectural curve ribbons bottom-right
    rib = Image.new("RGBA", (ZW, ZH), (0, 0, 0, 0))
    rd = ImageDraw.Draw(rib)
    # Soft blue curved ribbon
    rd.ellipse([ZW * 0.58, ZH * 0.52, ZW * 1.28, ZH * 1.65], outline=(30, 124, 248, 42), width=110)
    rd.ellipse([ZW * 0.65, ZH * 0.68, ZW * 1.22, ZH * 1.48], outline=(255, 122, 26, 48), width=56)
    # Subtle top-right dot grid
    for dx in range(ZW - 340, ZW - 60, 34):
        for dy in range(60, 230, 34):
            rd.ellipse([dx, dy, dx + 5, dy + 5], fill=(27, 34, 60, 22))
    rib = rib.filter(ImageFilter.GaussianBlur(0.8))
    zb = Image.alpha_composite(zb, rib)

    # Refined corner lockup top-left (stays cleanly clear of speaker head!)
    lk = lockup_light.resize((416, 130), Image.Resampling.LANCZOS)
    zb.paste(lk, (78, 66), lk)
    # Subtle thin bottom accent bar
    zbd = ImageDraw.Draw(zb)
    zbd.rectangle([0, ZH - 12, int(ZW * 0.72), ZH], fill=(30, 124, 248, 220))
    zbd.rectangle([int(ZW * 0.72), ZH - 12, ZW, ZH], fill=(255, 122, 26, 235))
    zb.convert("RGB").save(DIG_DIR / "APRL_zoom_bg_FHD_1920x1080.png", optimize=True)

    # Slice 9 individual transparent Slack/KakaoTalk emojis from 19_lab_meme_emojis.jpg
    em_names = [
        "emoji_01_accept.png",
        "emoji_02_gpu_100.png",
        "emoji_03_debug.png",
        "emoji_04_coffee.png",
        "emoji_05_deadline.png",
        "emoji_06_lgtm.png",
        "emoji_07_reviewer2.png",
        "emoji_08_running.png",
        "emoji_09_go_home.png",
    ]
    em_img = np.array(Image.open(ASSETS / "19_lab_meme_emojis.jpg").convert("RGB"))
    eh, ew, _ = em_img.shape
    # Detect bright off-white sheet background median
    bg_med = np.median(em_img[:40, :40].reshape(-1, 3), axis=0)

    # Fixed reliable 3x3 cell bounds below the top header (y=130..1130)
    top_y = int(eh * 0.115)
    bot_y = int(eh * 0.98)
    row_h = (bot_y - top_y) / 3.0
    col_w = ew / 3.0

    for idx, fname in enumerate(em_names):
        r, c_i = divmod(idx, 3)
        y0 = int(top_y + r * row_h)
        y1 = int(top_y + (r + 1) * row_h)
        x0 = int(c_i * col_w)
        x1 = int((c_i + 1) * col_w)
        cell = em_img[y0:y1, x0:x1]
        # Exclude bottom caption text (approx bottom 17% of each cell)
        ch_full = cell.shape[0]
        raw_art = cell[: int(ch_full * 0.83), :]
        # Pad with 28px background border so dilated white sticker border NEVER touches image edges
        pad_b = 28
        bg_tuple = tuple(int(v) for v in bg_med)
        art_cell = cv2.copyMakeBorder(raw_art, pad_b, pad_b, pad_b, pad_b, cv2.BORDER_CONSTANT, value=bg_tuple)
        # Build mask of non-background pixels (sticker interior + crisp white outline)
        diff = np.linalg.norm(art_cell.astype(np.float32) - bg_med, axis=2)
        fg_core = (diff > 28).astype(np.uint8)
        # Keep only substantial connected components (removes tiny stray edge bleed)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(fg_core)
        core_clean = np.zeros_like(fg_core)
        for k in range(1, num):
            area = stats[k, cv2.CC_STAT_AREA]
            if area >= 220:
                core_clean[labels == k] = 1
        # Dilate gently to include the clean white sticker die-cut border
        k_border = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        sticker_mask = cv2.dilate(core_clean, k_border)
        # Fill any holes inside the sticker body
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        sticker_mask = cv2.morphologyEx(sticker_mask, cv2.MORPH_CLOSE, k_close)
        # Flood fill exterior from guaranteed-empty (0,0) corner to preserve internal white coffee mugs/eyes/paper
        sh, sw = sticker_mask.shape
        ff = np.zeros((sh + 2, sw + 2), np.uint8)
        inv = (1 - sticker_mask).astype(np.uint8)
        cv2.floodFill(inv, ff, (0, 0), 2)
        ext = (ff[1:-1, 1:-1] > 0).astype(np.uint8)
        final_mask = (1 - ext).astype(np.float32)
        final_mask = cv2.GaussianBlur(final_mask, (3, 3), 0.7)

        # Build crisp white die-cut background inside sticker_mask where pixels were near-white bg
        rgba_cell = np.dstack([art_cell.copy(), (final_mask * 255).astype(np.uint8)])
        # Clean slightly tinted off-white paper pixels inside the white sticker border to pure crisp white
        near_bg = (diff < 22) & (final_mask > 0.5)
        rgba_cell[near_bg, :3] = 255

        # Tight crop around sticker + fit onto 512x512 transparent square
        ys, xs = np.where(rgba_cell[:, :, 3] > 20)
        crop = Image.fromarray(rgba_cell[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1], mode="RGBA")
        cw, ch = crop.size
        target = 468
        sc = min(target / cw, target / ch)
        nw, nh = int(round(cw * sc)), int(round(ch * sc))
        crop = crop.resize((nw, nh), Image.Resampling.LANCZOS)
        out = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
        out.paste(crop, ((512 - nw) // 2, (512 - nh) // 2), crop)
        out.save(EMOJI_DIR / fname, optimize=True)


# ---------------------------------------------------------------------------
# 5. Print Guide & 4 Purpose-Grouped ZIP Bundles
# ---------------------------------------------------------------------------
def build_bundles():
    print("[5/6] Writing print guide and packaging 4 ZIP bundles...")
    guide_txt = """====================================================
APRL 랩 로고·굿즈 원본 벡터 및 인쇄 제작 가이드
====================================================

1. 파일 구성 안내
- aprl_robot_head_symbol.ai / .svg / .pdf
  : 순수 기하학 베지어 벡터 원본 (자수, PVC 와펜, 에나멜 핀, 실리콘 금형, PCB 외곽선 권장)
  : 원본 디자인 기준 '왼쪽 단일 파란 귀'로 정리 완료

- aprl_robot_head_mono_black.ai / .svg
  aprl_robot_head_mono_white.ai / .svg
  : 단색 실루엣 벡터 (레이저 각인, 가죽 불박, 단색 실크스크린, PCB 실크스크린)

- aprl_wordmark_lockup.ai / .svg / .pdf
  : 가로형 조합 로고 (Page 1: 밝은 배경용, Page 2: 다크 네이비 배경용)
  : 랜야드, 직조 라벨, 우산 커버, 명함, 피규어 베이스용

- aprl_sub_icons.ai / .svg
  : 브랜드 보조 그래픽 (+ / O / 반짝임)

- aprl_logo_2d_vector.ai / .svg / .pdf
  : 2D 스플래터 일러스트 로고 풀 컬러 벡터 트레이스 (의류 DTG/나염, 에코백, 대형 배너)

- aprl_logo_2d_diecut.ai / .pdf
  aprl_logo_3d_diecut.ai / .pdf
  : 100mm x 100mm 기준 300DPI 투명 아트워크 + 칼선(CutContour, #EC008C 마젠타) 포함
  : 비닐 스티커, 투명 아크릴 키링 발주용

2. 브랜드 컬러 스펙 (HEX)
- Robot Orange : #FF7A1A
- Cobalt Blue  : #1E7CF8
- Glow Yellow  : #FFC93C
- Pop Pink     : #F44E77
- Visor Navy   : #1B223C
- Outline Dark : #141824

3. 발주 시 유의사항
- 본 패키지의 .ai 파일은 Adobe Illustrator에서 편집 가능한 순수 벡터 PDF 호환 포맷입니다.
- 칼선 스티커·아크릴 발주 시 마젠타(#EC008C) 선을 별도 CutContour 별색 레이어로 지정해 전달하세요.
- 대량 양산 전에는 소량 샘플 1회 인쇄/자수 감리를 권장합니다.
"""
    (VEC_DIR / "README_PRINT_GUIDE.txt").write_text(guide_txt, encoding="utf-8")

    # Bundle 1: Vectors
    with zipfile.ZipFile(BUNDLE_DIR / "APRL_01_Logo_Vector_AI_SVG.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(VEC_DIR.iterdir()):
            if f.is_file():
                zf.write(f, arcname=f"vector/{f.name}")

    # Bundle 2: Print PNGs 300DPI
    with zipfile.ZipFile(BUNDLE_DIR / "APRL_02_Print_PNG_300DPI.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(PNG_DIR.iterdir()):
            if f.is_file():
                zf.write(f, arcname=f"print_png/{f.name}")

    # Bundle 3: Digital pack (4K + Zoom + 9 Slack emojis + emoji sheet)
    with zipfile.ZipFile(BUNDLE_DIR / "APRL_03_Digital_Slack_Zoom_4K.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(DIG_DIR.iterdir()):
            if f.is_file():
                zf.write(f, arcname=f"digital/{f.name}")
        for f in sorted(EMOJI_DIR.iterdir()):
            if f.is_file():
                zf.write(f, arcname=f"digital/emojis/{f.name}")
        zf.write(ASSETS / "19_lab_meme_emojis.jpg", arcname="digital/APRL_emoji_sheet_original.jpg")

    # Bundle 4: All 20 high-res mockups + original 2 logo JPGs
    with zipfile.ZipFile(BUNDLE_DIR / "APRL_04_All_20_Mockups_HD.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(ASSETS.iterdir()):
            if f.is_file() and f.suffix.lower() in (".jpg", ".png"):
                zf.write(f, arcname=f"mockups/{f.name}")


# ---------------------------------------------------------------------------
# 6. QA Contact Sheets for Visual Inspection
# ---------------------------------------------------------------------------
def make_checker(w: int, h: int, sq: int = 24) -> Image.Image:
    yy, xx = np.indices((h, w))
    grid = ((xx // sq) + (yy // sq)) % 2
    arr = np.where(grid[..., None] == 0, [226, 230, 236], [250, 250, 252]).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB").convert("RGBA")


def build_qa_sheets():
    print("[6/6] Rendering QA contact sheets...")
    # QA Sheet 1: Vectors & Transparent PNGs
    sw, sh = 1800, 1200
    qa1 = Image.new("RGB", (sw, sh), (242, 244, 248))
    d1 = ImageDraw.Draw(qa1)
    try:
        fn = ImageFont.truetype(FONT_BOLD_PATH, 22)
    except Exception:
        fn = ImageFont.load_default()

    def paste_panel(img: Image.Image, box: tuple[int, int, int, int], label: str, dark_bg: bool = False):
        x, y, bw, bh = box
        if dark_bg:
            bg = Image.new("RGBA", (bw, bh), (27, 34, 60, 255))
        else:
            bg = make_checker(bw, bh, 20)
        im = img.convert("RGBA")
        sc = min((bw - 32) / im.width, (bh - 58) / im.height)
        nw, nh = max(1, int(im.width * sc)), max(1, int(im.height * sc))
        im_r = im.resize((nw, nh), Image.Resampling.LANCZOS)
        bg.paste(im_r, ((bw - nw) // 2, 16 + (bh - 48 - nh) // 2), im_r)
        qa1.paste(bg.convert("RGB"), (x, y))
        d1.rectangle([x, y, x + bw, y + bh], outline=(190, 198, 214), width=2)
        d1.text((x + 12, y + bh - 30), label, font=fn, fill=(255, 255, 255) if dark_bg else (27, 34, 60))

    # Render AI files via PyMuPDF
    def render_ai(path: Path, page: int = 0) -> Image.Image:
        doc = fitz.open(path)
        pix = doc[page].get_pixmap(matrix=fitz.Matrix(2.2, 2.2), alpha=True)
        return Image.frombytes("RGBA", (pix.width, pix.height), pix.samples)

    paste_panel(render_ai(VEC_DIR / "aprl_robot_head_symbol.ai"), (24, 24, 560, 560), "aprl_robot_head_symbol.ai")
    paste_panel(render_ai(VEC_DIR / "aprl_logo_2d_vector.ai"), (620, 24, 560, 560), "aprl_logo_2d_vector.ai (vtracer)")
    paste_panel(render_ai(VEC_DIR / "aprl_logo_3d_diecut.ai"), (1216, 24, 560, 560), "aprl_logo_3d_diecut.ai (CutContour)")
    paste_panel(Image.open(PNG_DIR / "aprl_logo_2d_transparent_300dpi.png"), (24, 612, 560, 560), "logo_2d_transparent_300dpi.png")
    paste_panel(Image.open(PNG_DIR / "aprl_logo_3d_transparent_300dpi.png"), (620, 612, 560, 560), "logo_3d_transparent_300dpi.png", dark_bg=True)
    paste_panel(Image.open(PNG_DIR / "aprl_lockup_dark_300dpi.png"), (1216, 612, 560, 270), "lockup_dark_300dpi.png", dark_bg=True)
    paste_panel(render_ai(VEC_DIR / "aprl_logo_2d_diecut.ai"), (1216, 902, 560, 270), "aprl_logo_2d_diecut.ai (CutContour)")
    qa1.save(QA_DIR / "qa_vectors_and_pngs.png")

    # QA Sheet 2: 4K Wallpaper, FHD Zoom BG, and 9 Slack Emojis on Dark Slack Theme
    qa2 = Image.new("RGB", (1800, 1140), (30, 34, 42))
    d2 = ImageDraw.Draw(qa2)
    wp = Image.open(DIG_DIR / "APRL_wallpaper_4K_3840x2160.png").resize((850, 478), Image.Resampling.LANCZOS)
    zb = Image.open(DIG_DIR / "APRL_zoom_bg_FHD_1920x1080.png").resize((850, 478), Image.Resampling.LANCZOS)
    qa2.paste(wp, (32, 32))
    qa2.paste(zb, (918, 32))
    d2.text((32, 520), "APRL_wallpaper_4K_3840x2160.png", font=fn, fill=(230, 235, 245))
    d2.text((918, 520), "APRL_zoom_bg_FHD_1920x1080.png", font=fn, fill=(230, 235, 245))

    em_files = sorted(EMOJI_DIR.glob("*.png"))
    for idx, ef in enumerate(em_files):
        col = idx % 5
        row = idx // 5
        ex = 32 + col * 348
        ey = 576 + row * 270
        card = Image.new("RGBA", (320, 240), (42, 46, 56, 255))
        eim = Image.open(ef).convert("RGBA").resize((190, 190), Image.Resampling.LANCZOS)
        card.paste(eim, ((320 - 190) // 2, 10), eim)
        qa2.paste(card.convert("RGB"), (ex, ey))
        d2.text((ex + 14, ey + 206), ef.name, font=fn, fill=(220, 226, 238))
    qa2.save(QA_DIR / "qa_digital_and_emojis.png")


def print_summary():
    print("\n=== GENERATED FILE SIZES ===")
    for sub in (VEC_DIR, PNG_DIR, DIG_DIR, EMOJI_DIR, BUNDLE_DIR):
        print(f"\n[{sub.relative_to(ROOT)}]")
        for f in sorted(sub.iterdir()):
            if f.is_file():
                kb = f.stat().st_size / 1024.0
                if kb > 1024:
                    print(f"  {f.name:44s} {kb/1024:6.2f} MB")
                else:
                    print(f"  {f.name:44s} {kb:6.1f} KB")


if __name__ == "__main__":
    rgba2, rgba3 = build_logo_300dpi_pngs()
    write_robot_symbol_files()
    build_2d_vector_and_diecuts(rgba2, rgba3)
    build_digital_assets()
    build_bundles()
    build_qa_sheets()
    print_summary()
    print("\nDONE.")
