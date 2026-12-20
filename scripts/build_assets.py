"""Build APRL lab high-resolution print, vector (.ai/.svg/.pdf), digital, and ZIP download suite."""

from __future__ import annotations

import math
import os
import re
import tempfile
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
from scipy.ndimage import distance_transform_edt
import vtracer

ROOT = Path(r"C:\Users\gsk\.gemini\antigravity\scratch\aprl-goods-briefing")
ASSETS = ROOT / "assets"
DL = ROOT / "downloads"
VEC_DIR = DL / "vector"
PNG_DIR = DL / "print_png"
DIG_DIR = DL / "digital"
THUMB_DIR = DIG_DIR / "thumbs"
EMOJI_DIR = DIG_DIR / "emojis"
BUNDLE_DIR = DL / "bundles"
QA_DIR = Path(tempfile.gettempdir()) / "aprl_goods_briefing_qa"

for d in (VEC_DIR, PNG_DIR, DIG_DIR, THUMB_DIR, EMOJI_DIR, BUNDLE_DIR, QA_DIR):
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
FONT_MONO_PATH = r"C:\Windows\Fonts\consolab.ttf"
if not Path(FONT_MONO_PATH).exists():
    FONT_MONO_PATH = FONT_BOLD_PATH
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


def _fit_4point_star_alpha(patch_rgb: np.ndarray, scale_factor: int) -> tuple[np.ndarray, np.ndarray]:
    """Fit a crisp symmetrical 4-point superellipse sparkle to a pastel star patch."""
    ph, pw = patch_rgb.shape[:2]
    patch = patch_rgb.astype(np.float32)

    border = np.zeros((ph, pw), bool)
    bw = max(4, 3 * scale_factor)
    border[:bw, :] = True
    border[-bw:, :] = True
    border[:, :bw] = True
    border[:, -bw:] = True
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    A_mat = np.column_stack([np.ones(border.sum()), xx[border], yy[border]])
    bg_plane = np.zeros_like(patch)
    for ch in range(3):
        coef, _, _, _ = np.linalg.lstsq(A_mat, patch[border, ch], rcond=None)
        bg_plane[:, :, ch] = coef[0] + coef[1] * xx + coef[2] * yy

    diff = np.linalg.norm(patch - bg_plane, axis=2)
    mask = (diff > 10.5).astype(np.uint8)
    _, lbl, _, _ = cv2.connectedComponentsWithStats(mask)
    cl = lbl[ph // 2, pw // 2]
    if cl == 0:
        return np.zeros((ph, pw), np.float32), patch_rgb

    sm = lbl == cl
    ys, xs = np.where(sm)
    core = sm & (diff > np.percentile(diff[sm], 50))
    w_core = diff[core]
    yy_c, xx_c = np.where(core)
    cx = float(np.sum(xx_c * w_core) / np.sum(w_core))
    cy = float(np.sum(yy_c * w_core) / np.sum(w_core))

    rx = max(cx - xs.min(), xs.max() - cx) * 0.96
    ry = max(cy - ys.min(), ys.max() - cy) * 0.96

    nx = np.abs((xx - cx) / max(rx, 1.0))
    ny = np.abs((yy - cy) / max(ry, 1.0))
    best_p, best_iou = 0.48, -1.0
    for p in np.linspace(0.38, 0.58, 41):
        cand = (np.power(nx + 1e-6, p) + np.power(ny + 1e-6, p)) <= 1.0
        inter = np.logical_and(cand, sm).sum()
        union = np.logical_or(cand, sm).sum()
        iou = inter / max(union, 1)
        if iou > best_iou:
            best_iou, best_p = iou, p

    f_val = np.power(nx + 1e-6, best_p) + np.power(ny + 1e-6, best_p)
    gx = best_p * np.power(nx + 1e-4, best_p - 1.0) / max(rx, 1.0)
    gy = best_p * np.power(ny + 1e-4, best_p - 1.0) / max(ry, 1.0)
    gmag = np.sqrt(gx * gx + gy * gy) + 1e-4
    sdf = (1.0 - f_val) / gmag
    alpha = np.clip((sdf + 0.9) / 1.8, 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)

    if (f_val < 0.72).sum() > 20:
        solid = f_val < 0.78
        _, idx = distance_transform_edt(~solid, return_indices=True)
        ext_rgb = patch[idx[0], idx[1]]
        blend = np.clip((f_val - 0.68) / 0.28, 0.0, 1.0)[..., None]
        star_rgb = patch * (1.0 - blend) + ext_rgb * blend
    else:
        star_rgb = patch
    return alpha.astype(np.float32), np.clip(star_rgb, 0, 255).astype(np.uint8)


def extract_logo_2d_studio(im_rgb: np.ndarray) -> np.ndarray:
    """Remove textured off-white paper background INCLUDING enclosed holes (e.g. pink O ring)."""
    fimg = im_rgb.astype(np.float32)
    corners = np.concatenate(
        [
            fimg[:16, :16].reshape(-1, 3),
            fimg[:16, -16:].reshape(-1, 3),
            fimg[-16:, :16].reshape(-1, 3),
            fimg[-16:, -16:].reshape(-1, 3),
        ],
        axis=0,
    )
    ref = np.median(corners, axis=0)
    dist = np.linalg.norm(fimg - ref, axis=2)
    maxc = fimg.max(axis=2)
    minc = fimg.min(axis=2)
    sat = maxc - minc

    bg_cand = ((dist < 44.0) | ((maxc > 232) & (sat < 18))).astype(np.uint8)
    num_b, lbl_b, st_b, _ = cv2.connectedComponentsWithStats(bg_cand)
    bg_mask = np.zeros_like(bg_cand)
    for i in range(1, num_b):
        if st_b[i, cv2.CC_STAT_AREA] >= 25:
            bg_mask[lbl_b == i] = 1

    fg_mask = (1 - bg_mask).astype(np.uint8)
    num_f, lbl_f, st_f, _ = cv2.connectedComponentsWithStats(fg_mask)
    clean_fg = np.zeros_like(fg_mask)
    for i in range(1, num_f):
        if st_f[i, cv2.CC_STAT_AREA] >= 90:
            clean_fg[lbl_f == i] = 1

    dist_in = distance_transform_edt(clean_fg > 0).astype(np.float32)
    dist_out = distance_transform_edt(clean_fg == 0).astype(np.float32)
    sdf = dist_in - dist_out
    sdf_smooth = cv2.GaussianBlur(sdf, (0, 0), 0.7)
    alpha = np.clip((sdf_smooth - 0.35 + 0.75) / 1.5, 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)

    solid_fg = (dist_in >= 2.0) & (alpha > 0.99)
    _, nearest_idx = distance_transform_edt(~solid_fg, return_indices=True)
    ext_rgb = im_rgb[nearest_idx[0], nearest_idx[1]].astype(np.float32)
    edge_blend = np.clip((1.8 - dist_in) / 1.4, 0.0, 1.0)[..., None]
    out_rgb = fimg * (1.0 - edge_blend) + ext_rgb * edge_blend
    out_rgb = np.where((alpha > 0.002)[..., None], out_rgb, 0.0)

    return np.dstack([np.clip(out_rgb, 0, 255).astype(np.uint8), np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)])


def extract_logo_3d_studio(im_rgb: np.ndarray) -> np.ndarray:
    """Studio-grade CIE-Lab gradient watershed + SDF anti-aliasing + edge color extension.

    Cleanly removes all exterior glows AND all enclosed interior background pockets
    (A/P/R counters, R-L gap, R legs V-gap, robot chin gap, A-P sliver, pink O ring center)
    without chewing specular highlights or losing the two 4-point pastel sparkles.
    """
    S = 2
    h0, w0 = im_rgb.shape[:2]
    H, W = h0 * S, w0 * S
    im_up = np.array(Image.fromarray(im_rgb).resize((W, H), Image.Resampling.LANCZOS))

    im_dn = cv2.bilateralFilter(im_up, d=5, sigmaColor=14, sigmaSpace=2.5)
    lab_u8 = cv2.cvtColor(im_dn, cv2.COLOR_RGB2LAB)
    lab = lab_u8.astype(np.float32)
    L = lab[:, :, 0] * (100.0 / 255.0)
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0
    C = np.sqrt(a * a + b * b)

    gx = cv2.Scharr(lab, cv2.CV_32F, 1, 0) / 32.0
    gy = cv2.Scharr(lab, cv2.CV_32F, 0, 1) / 32.0
    grad = np.sqrt(np.sum(gx * gx + gy * gy, axis=2))

    # 1. Definite exterior background markers (smooth bright low-chroma pixels from borders)
    bg_soft = (((L > 91.5) & (C < 26.0)) | ((L > 94.5) & (C < 34.0))) & (grad < 7.5)
    bg_u8 = bg_soft.astype(np.uint8)
    ff = np.zeros((H + 2, W + 2), np.uint8)
    for x in range(0, W, 4):
        if bg_u8[0, x] and ff[1, x + 1] == 0:
            cv2.floodFill(bg_u8.copy(), ff, (x, 0), 2)
        if bg_u8[H - 1, x] and ff[H, x + 1] == 0:
            cv2.floodFill(bg_u8.copy(), ff, (x, H - 1), 2)
    for y in range(0, H, 4):
        if bg_u8[y, 0] and ff[y + 1, 1] == 0:
            cv2.floodFill(bg_u8.copy(), ff, (0, y), 2)
        if bg_u8[y, W - 1] and ff[y + 1, W] == 0:
            cv2.floodFill(bg_u8.copy(), ff, (W - 1, y), 2)
    ext_bg = (ff[1:-1, 1:-1] > 0).astype(np.uint8)
    def_bg = cv2.erode(ext_bg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    # Seed every enclosed/narrow background pocket (coordinates relative to 1024x1024 source)
    sx_scale = W / 1024.0
    sy_scale = H / 1024.0
    smooth_bg_region = ((L > 86.0) & (C < 28.0) & (grad < 7.5)).astype(np.uint8)
    hole_seeds_1024 = [
        (164, 281),  # Pink O ring inner hole
        (230, 634),  # A inner triangle
        (468, 578),  # P inner D-hole
        (665, 583),  # R inner D-hole
        (745, 668),  # R-L trapped pocket
        (648, 750),  # R legs bottom V-gap
        (643, 720),  # R legs upper V-tip
        (615, 463),  # Robot chin - R top gap
        (337, 592),  # A-P narrow V-sliver upper
        (340, 606),  # A-P narrow V-sliver needle tip
        (759, 488),  # R-L top V-sliver
    ]
    for sx1, sy1 in hole_seeds_1024:
        sx, sy = int(round(sx1 * sx_scale)), int(round(sy1 * sy_scale))
        if smooth_bg_region[sy, sx]:
            hff = np.zeros((H + 2, W + 2), np.uint8)
            cv2.floodFill(smooth_bg_region.copy(), hff, (sx, sy), 2)
            hmask = (hff[1:-1, 1:-1] > 0).astype(np.uint8)
            if 10 <= hmask.sum() <= 60000 * S * S:
                if hmask.sum() > 200 * S * S:
                    hmask = cv2.erode(hmask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                elif hmask.sum() > 40 * S * S:
                    hmask = cv2.erode(hmask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
                def_bg = np.maximum(def_bg, hmask)
        cv2.circle(def_bg, (sx, sy), 1, 1, -1)

    # 2. Definite foreground markers
    fg_raw = ((L < 86.0) | (C > 30.0)) & (ext_bg == 0)
    fg_u8 = fg_raw.astype(np.uint8)
    fg_u8[def_bg > 0] = 0
    def_fg = cv2.erode(fg_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    # Protect the 8 floating glossy spheres
    small_fg_centers_1024 = [
        (298, 118, 12),
        (313, 217, 9),
        (129, 389, 7),
        (95, 502, 7),
        (310, 928, 12),
        (669, 916, 10),
        (772, 304, 9),
        (935, 371, 8),
    ]
    for cx1, cy1, r1 in small_fg_centers_1024:
        cx, cy = int(round(cx1 * sx_scale)), int(round(cy1 * sy_scale))
        r_core = max(2, int(round(r1 * 0.45 * S)))
        cv2.circle(def_fg, (cx, cy), r_core, 1, -1)
        def_bg[max(0, cy - r_core - 2) : min(H, cy + r_core + 3), max(0, cx - r_core - 2) : min(W, cx + r_core + 3)] = 0

    # Extract the 2 pastel 4-point sparkles analytically so tips are razor-sharp
    star_specs = [
        (228, 880, 42),  # bottom-left light-blue star
        (841, 364, 48),  # right yellow star
    ]
    star_alpha_full = np.zeros((H, W), np.float32)
    star_rgb_full = im_up.copy()
    for cx1, cy1, half1 in star_specs:
        cx, cy = int(round(cx1 * sx_scale)), int(round(cy1 * sy_scale))
        hf = int(round(half1 * S))
        x0, y0, x1, y1 = cx - hf, cy - hf, cx + hf, cy + hf
        sa, srgb = _fit_4point_star_alpha(im_up[y0:y1, x0:x1], S)
        star_alpha_full[y0:y1, x0:x1] = np.maximum(star_alpha_full[y0:y1, x0:x1], sa)
        mask_s = sa > 0.01
        star_rgb_full[y0:y1, x0:x1][mask_s] = srgb[mask_s]
        def_fg[y0:y1, x0:x1] = 0
        def_bg[y0:y1, x0:x1] = 1

    def_bg[def_fg > 0] = 0

    # 3. Marker-controlled watershed on CIE-Lab
    markers = np.zeros((H, W), dtype=np.int32)
    markers[def_bg > 0] = 1
    markers[def_fg > 0] = 2
    cv2.watershed(lab_u8, markers)

    fg_mask = (markers == 2).astype(np.uint8)
    num_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(fg_mask)
    clean_fg = np.zeros_like(fg_mask)
    for i in range(1, num_c):
        if st_c[i, cv2.CC_STAT_AREA] >= 35 * S * S:
            clean_fg[lbl_c == i] = 1

    # 4. Signed Distance Field subpixel smoothing + crisp smoothstep AA
    dist_in = distance_transform_edt(clean_fg > 0).astype(np.float32)
    dist_out = distance_transform_edt(clean_fg == 0).astype(np.float32)
    sdf = dist_in - dist_out
    sdf_smooth = cv2.GaussianBlur(sdf, (0, 0), 1.3)

    inset = 0.72
    half_w = 1.05
    alpha = np.clip((sdf_smooth - inset + half_w) / (2.0 * half_w), 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)

    # 5. Foreground edge color extension (zero-halo defringing against dark backgrounds)
    solid_fg = (dist_in >= 2.8) & (alpha > 0.99)
    _, nearest_idx = distance_transform_edt(~solid_fg, return_indices=True)
    ext_rgb = im_up[nearest_idx[0], nearest_idx[1]].astype(np.float32)
    orig_rgb = im_up.astype(np.float32)

    edge_blend = np.clip((2.5 - dist_in) / 1.9, 0.0, 1.0)[..., None]
    out_rgb = orig_rgb * (1.0 - edge_blend) + ext_rgb * edge_blend

    star_region = star_alpha_full > 0.002
    alpha = np.maximum(alpha, star_alpha_full)
    out_rgb = np.where(star_region[..., None], star_rgb_full.astype(np.float32), out_rgb)
    out_rgb = np.where((alpha > 0.002)[..., None], out_rgb, 0.0)

    return np.dstack([np.clip(out_rgb, 0, 255).astype(np.uint8), np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)])


def build_logo_300dpi_pngs() -> tuple[np.ndarray, np.ndarray]:
    print("[1/6] Building 300 DPI transparent logo PNGs (studio Lab-watershed cutout)...")
    # 2D Logo (textured off-white paper bg + enclosed holes like pink O ring)
    im2 = np.array(Image.open(ASSETS / "logo_2d.jpg").convert("RGB"))
    rgba2 = extract_logo_2d_studio(im2)
    out2 = trim_and_pad_square(rgba2, out_size=3000, pad_ratio=0.05)
    out2.save(PNG_DIR / "aprl_logo_2d_transparent_300dpi.png", dpi=(300, 300), optimize=True)

    # 3D Logo (studio Lab-watershed cutout with zero trapped cream/white holes & zero halo)
    im3 = np.array(Image.open(ASSETS / "logo_3d.jpg").convert("RGB"))
    rgba3 = extract_logo_3d_studio(im3)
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
    # Full official lab name: APRL / Autonomy and Perceptual Robotics Lab
    for ext in (".pdf", ".ai"):
        p = VEC_DIR / f"aprl_wordmark_lockup{ext}"
        c = rl_canvas.Canvas(str(p), pagesize=(185 * mm, 50 * mm))
        c.setTitle("APRL Wordmark Lockup — Autonomy and Perceptual Robotics Lab (Light & Dark)")
        # Page 1: Light background
        draw_robot_head_rl(c, 26 * mm, 26 * mm, 36 * mm, mode="color")
        c.setFillColorRGB(*hex_to_rgb01(NAVY))
        c.setFont("APRLBold", 38)
        c.drawString(49 * mm, 24 * mm, "APRL")
        c.setFillColorRGB(*hex_to_rgb01(BLUE))
        c.setFont("APRLBold", 14.5)
        c.drawString(49.5 * mm, 13.5 * mm, "Autonomy and Perceptual Robotics Lab")
        c.showPage()
        # Page 2: Dark Navy background
        c.setFillColorRGB(*hex_to_rgb01(NAVY))
        c.rect(0, 0, 185 * mm, 50 * mm, stroke=0, fill=1)
        draw_robot_head_rl(c, 26 * mm, 26 * mm, 36 * mm, mode="color")
        c.setFillColorRGB(1, 1, 1)
        c.setFont("APRLBold", 38)
        c.drawString(49 * mm, 24 * mm, "APRL")
        c.setFillColorRGB(*hex_to_rgb01(YELLOW))
        c.setFont("APRLBold", 14.5)
        c.drawString(49.5 * mm, 13.5 * mm, "Autonomy and Perceptual Robotics Lab")
        c.showPage()
        c.save()

    # Standalone SVG lockup (light version)
    lockup_svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="1850" height="500" viewBox="0 0 1850 500">
  <title>APRL — Autonomy and Perceptual Robotics Lab Wordmark Lockup</title>
  <g transform="translate(250,268) scale(1.62)">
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
  <text x="485" y="275" font-family="Segoe UI, Arial, sans-serif" font-weight="800" font-size="215" fill="{NAVY}" letter-spacing="-3">APRL</text>
  <text x="490" y="366" font-family="Segoe UI, Arial, sans-serif" font-weight="700" font-size="68" fill="{BLUE}" letter-spacing="0.5">Autonomy and Perceptual Robotics Lab</text>
</svg>
"""
    (VEC_DIR / "aprl_wordmark_lockup.svg").write_text(lockup_svg, encoding="utf-8")

    # 300 DPI Transparent Lockup PNGs (Light & Dark)
    for variant, text_rgb, sub_rgb, fname in [
        ("light", NAVY, BLUE, "aprl_lockup_light_300dpi.png"),
        ("dark", "#FFFFFF", YELLOW, "aprl_lockup_dark_300dpi.png"),
    ]:
        svg_txt = lockup_svg.replace(f'fill="{NAVY}" letter-spacing="-3"', f'fill="{text_rgb}" letter-spacing="-3"').replace(
            f'fill="{BLUE}" letter-spacing="0.5"', f'fill="{sub_rgb}" letter-spacing="0.5"'
        )
        doc_l = fitz.open(stream=svg_txt.encode("utf-8"), filetype="svg")
        pix_l = doc_l[0].get_pixmap(matrix=fitz.Matrix(3700 / doc_l[0].rect.width, 1000 / doc_l[0].rect.height), alpha=True)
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

    # 4K Desktop Wallpaper (3840x2160) — ultra-clean anti-aliased dark navy flagship composition
    W, H = 3840, 2160
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Deep navy gradient base with subtle vignette
    t = np.clip((yy / H) * 0.72 + (xx / W) * 0.28, 0, 1)
    c_top = np.array([13, 20, 44], dtype=np.float32)
    c_bot = np.array([24, 35, 68], dtype=np.float32)
    base = c_top * (1.0 - t[..., None]) + c_bot * t[..., None]

    # Ambient radial glows (cobalt blue left/center-left, warm orange center-right)
    d_blue = np.sqrt(((xx - W * 0.30) / (W * 0.36)) ** 2 + ((yy - H * 0.48) / (H * 0.52)) ** 2)
    d_orange = np.sqrt(((xx - W * 0.70) / (W * 0.32)) ** 2 + ((yy - H * 0.48) / (H * 0.48)) ** 2)
    glow_b = np.exp(-(d_blue ** 2) * 1.85)[..., None] * np.array([30, 124, 248], dtype=np.float32) * 0.30
    glow_o = np.exp(-(d_orange ** 2) * 1.95)[..., None] * np.array([255, 122, 26], dtype=np.float32) * 0.22
    base = base + glow_b + glow_o

    # Analytical anti-aliased tech grid (softly faded near edges)
    step = 160.0
    gx_dist = np.minimum(xx % step, step - (xx % step))
    gy_dist = np.minimum(yy % step, step - (yy % step))
    grid_line = np.maximum(np.clip(1.0 - gx_dist / 1.35, 0.0, 1.0), np.clip(1.0 - gy_dist / 1.35, 0.0, 1.0))
    # Fade grid subtly toward center behind logo and softly near corners
    rad_c = np.sqrt(((xx - W * 0.5) / (W * 0.52)) ** 2 + ((yy - H * 0.48) / (H * 0.54)) ** 2)
    grid_fade = np.clip(1.0 - 0.45 * np.maximum(0.0, rad_c - 0.55), 0.25, 1.0)
    base = base + (grid_line * grid_fade * 11.0)[..., None]

    # Analytical silky anti-aliased diagonal accent light beams (zero stair-stepping!)
    def add_aa_beam(
        buf: np.ndarray,
        p0: tuple[float, float],
        p1: tuple[float, float],
        rgb: tuple[float, float, float],
        core_w: float = 2.0,
        glow_w: float = 26.0,
        intensity: float = 0.52,
    ):
        x0, y0 = p0
        x1, y1 = p1
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy
        s = np.clip(((xx - x0) * dx + (yy - y0) * dy) / L2, 0.0, 1.0)
        px_l = x0 + s * dx
        py_l = y0 + s * dy
        d = np.sqrt((xx - px_l) ** 2 + (yy - py_l) ** 2)
        # Taper softly at beam ends (clamp sin >= 0 to avoid float32 NaN at s=1.0)
        taper = np.maximum(0.0, np.sin(np.pi * s)) ** 0.75
        core = np.exp(-((d / core_w) ** 2)) * 0.85
        halo = np.exp(-((d / glow_w) ** 2)) * 0.28
        beam = (core + halo) * taper * intensity
        buf += beam[..., None] * np.array(rgb, dtype=np.float32)

    add_aa_beam(base, (-120.0, H * 0.92), (W * 0.42, H * 0.12), (255, 138, 42), core_w=2.2, glow_w=32.0, intensity=0.55)
    add_aa_beam(base, (W * 0.58, H * 0.98), (W + 120.0, H * 0.18), (56, 152, 255), core_w=2.2, glow_w=34.0, intensity=0.58)
    # Subtle soft sweeping arc accent (anti-aliased) matching mockup vibe
    arc_cx, arc_cy = W * 0.86, H * 1.18
    arc_r = H * 1.06
    arc_d = np.abs(np.sqrt((xx - arc_cx) ** 2 + (yy - arc_cy) ** 2) - arc_r)
    arc_fade = np.clip((xx - W * 0.45) / (W * 0.35), 0.0, 1.0) * np.clip((H * 0.95 - yy) / (H * 0.45), 0.0, 1.0)
    arc_beam = (np.exp(-((arc_d / 2.2) ** 2)) * 0.45 + np.exp(-((arc_d / 28.0) ** 2)) * 0.16) * arc_fade
    base += arc_beam[..., None] * np.array([72, 168, 255], dtype=np.float32)

    wp = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    # Center 3D APRL logo with natural dual-tone ambient glow & subtle depth shadow
    lsize = 1360
    l3_res = logo3d.resize((lsize, lsize), Image.Resampling.LANCZOS)
    px, py = (W - lsize) // 2, (H - lsize) // 2 - 48
    l_alpha = l3_res.split()[3]

    # Soft cobalt-blue ambient halo behind logo
    glow_mask = l_alpha.filter(ImageFilter.GaussianBlur(54))
    glow_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    glow_fill = Image.new("RGBA", (lsize, lsize), (36, 130, 250, 72))
    glow_layer.paste(glow_fill, (px, py), glow_mask)
    wp = Image.alpha_composite(wp, glow_layer)

    # Subtle dark depth shadow directly behind logo for crisp 3D lift
    sh_mask = l_alpha.filter(ImageFilter.GaussianBlur(22))
    sh_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh_fill = Image.new("RGBA", (lsize, lsize), (5, 9, 22, 115))
    sh_layer.paste(sh_fill, (px, py + 16), sh_mask)
    wp = Image.alpha_composite(wp, sh_layer)

    wp.paste(l3_res, (px, py), l3_res)

    # Helper for optically tracked centered typography at 4K
    def draw_tracked_centered(draw: ImageDraw.ImageDraw, y: int, text: str, font: ImageFont.FreeTypeFont, fill, tracking: float = 6.0):
        advances = [draw.textlength(ch, font=font) for ch in text]
        total_w = sum(advances) + tracking * max(0, len(text) - 1)
        x = (W - total_w) * 0.5
        for ch, adv in zip(text, advances):
            draw.text((x, y), ch, font=font, fill=fill)
            x += adv + tracking

    # Official full lab name (no redundant "APRL LAB"!)
    FULL_LAB_UPPER = "AUTONOMY AND PERCEPTUAL ROBOTICS LAB"
    wd = ImageDraw.Draw(wp)
    try:
        fnt_sub = ImageFont.truetype(FONT_BOLD_PATH, 30)
        fnt_sub_sm = ImageFont.truetype(FONT_BOLD_PATH, 26)
        fnt_aprl_mid = ImageFont.truetype(FONT_BOLD_PATH, 54)
    except Exception:
        fnt_sub = fnt_sub_sm = fnt_aprl_mid = ImageFont.load_default()
    draw_tracked_centered(wd, H - 144, FULL_LAB_UPPER, fnt_sub, (218, 228, 248, 190), tracking=6.5)
    wp_rgb = wp.convert("RGB")
    wp_rgb.save(DIG_DIR / "APRL_wallpaper_4K_3840x2160.png", optimize=True)
    wp_rgb.resize((800, 450), Image.Resampling.LANCZOS).save(THUMB_DIR / "wp_01_midnight_grid.jpg", quality=92, optimize=True)

    # -----------------------------------------------------------------------
    # 4K Wallpaper #02 — Studio Light 3D (Warm Ceramic Daylight Minimal)
    # -----------------------------------------------------------------------
    logo2d = Image.open(PNG_DIR / "aprl_logo_2d_transparent_300dpi.png").convert("RGBA")
    robot_sym = Image.open(PNG_DIR / "aprl_robot_head_symbol_300dpi.png").convert("RGBA")

    t2 = np.clip((yy / H) * 0.65 + (xx / W) * 0.35, 0.0, 1.0)
    c2_top = np.array([250, 248, 244], dtype=np.float32)
    c2_bot = np.array([235, 240, 248], dtype=np.float32)
    b2 = c2_top * (1.0 - t2[..., None]) + c2_bot * t2[..., None]

    # Soft pastel atmospheric mist blobs (cobalt top-left, warm peach right-bottom, gentle pink left-mid)
    d2_b = np.sqrt(((xx - W * 0.22) / (W * 0.36)) ** 2 + ((yy - H * 0.28) / (H * 0.45)) ** 2)
    d2_o = np.sqrt(((xx - W * 0.78) / (W * 0.36)) ** 2 + ((yy - H * 0.72) / (H * 0.48)) ** 2)
    d2_p = np.sqrt(((xx - W * 0.18) / (W * 0.24)) ** 2 + ((yy - H * 0.78) / (H * 0.32)) ** 2)
    # Soft tint blend toward pastel hues (stays ultra-light & airy)
    w_b = np.exp(-(d2_b ** 2) * 1.8)[..., None] * 0.14
    w_o = np.exp(-(d2_o ** 2) * 1.8)[..., None] * 0.13
    w_p = np.exp(-(d2_p ** 2) * 2.2)[..., None] * 0.07
    b2 = b2 * (1.0 - w_b) + np.array([150, 198, 255], dtype=np.float32) * w_b
    b2 = b2 * (1.0 - w_o) + np.array([255, 192, 145], dtype=np.float32) * w_o
    b2 = b2 * (1.0 - w_p) + np.array([255, 182, 204], dtype=np.float32) * w_p

    # Ultra-subtle anti-aliased architectural dot matrix
    dstep = 72.0
    dx_d = np.minimum(xx % dstep, dstep - (xx % dstep))
    dy_d = np.minimum(yy % dstep, dstep - (yy % dstep))
    dr = np.sqrt(dx_d ** 2 + dy_d ** 2)
    dot_a = np.clip(1.0 - (dr - 1.4) / 1.1, 0.0, 1.0) * 0.055
    b2 = b2 * (1.0 - dot_a[..., None]) + np.array([27, 34, 60], dtype=np.float32) * dot_a[..., None]

    # Delicate sweeping anti-aliased pastel arcs in opposite corners
    def blend_arc_light(buf, cx_a, cy_a, rad_a, width_a, rgb_a, alpha_a):
        ad = np.abs(np.sqrt((xx - cx_a) ** 2 + (yy - cy_a) ** 2) - rad_a)
        a_m = np.clip(1.0 - (ad - width_a * 0.5) / 2.0, 0.0, 1.0) * alpha_a
        buf[:] = buf * (1.0 - a_m[..., None]) + np.array(rgb_a, dtype=np.float32) * a_m[..., None]

    blend_arc_light(b2, W * 1.06, H * 1.12, H * 0.88, 120.0, (30, 124, 248), 0.085)
    blend_arc_light(b2, W * 1.04, H * 1.10, H * 0.72, 54.0, (255, 122, 26), 0.095)
    blend_arc_light(b2, -W * 0.06, -H * 0.14, H * 0.72, 76.0, (30, 124, 248), 0.065)

    wp2 = Image.fromarray(np.clip(b2, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    l2_size = 1320
    l2_res = logo3d.resize((l2_size, l2_size), Image.Resampling.LANCZOS)
    p2x, p2y = (W - l2_size) // 2, (H - l2_size) // 2 - 48
    # Soft natural studio drop shadow
    l2_a = l2_res.split()[3]
    sh2_far = l2_a.filter(ImageFilter.GaussianBlur(44))
    sh2_near = l2_a.filter(ImageFilter.GaussianBlur(14))
    sh2_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh2_layer.paste(Image.new("RGBA", (l2_size, l2_size), (28, 42, 76, 36)), (p2x, p2y + 28), sh2_far)
    sh2_layer.paste(Image.new("RGBA", (l2_size, l2_size), (28, 42, 76, 32)), (p2x, p2y + 10), sh2_near)
    wp2 = Image.alpha_composite(wp2, sh2_layer)
    wp2.paste(l2_res, (p2x, p2y), l2_res)

    wd2 = ImageDraw.Draw(wp2)
    draw_tracked_centered(wd2, H - 144, FULL_LAB_UPPER, fnt_sub, (27, 34, 60, 168), tracking=6.5)
    wp2_rgb = wp2.convert("RGB")
    wp2_rgb.save(DIG_DIR / "APRL_wallpaper_02_studio_light_4K.png", optimize=True)
    wp2_rgb.resize((800, 450), Image.Resampling.LANCZOS).save(THUMB_DIR / "wp_02_studio_light.jpg", quality=92, optimize=True)

    # -----------------------------------------------------------------------
    # 4K Wallpaper #03 — LiDAR Blueprint (Autonomous Robotics CAD Schematic)
    # -----------------------------------------------------------------------
    cx3, cy3 = W * 0.5, H * 0.475
    rc3 = np.sqrt((xx - cx3) ** 2 + (yy - cy3) ** 2)
    ang3 = np.arctan2(yy - cy3, xx - cx3)  # [-pi, pi]

    # Deep engineering blueprint indigo gradient
    b3 = np.zeros((H, W, 3), dtype=np.float32)
    r_norm = np.clip(rc3 / (W * 0.62), 0.0, 1.0)
    b3_in = np.array([15, 42, 96], dtype=np.float32)
    b3_out = np.array([7, 19, 46], dtype=np.float32)
    b3 = b3_in * (1.0 - r_norm[..., None]) + b3_out * r_norm[..., None]

    # Dual-scale blueprint drafting grid (minor 48px + major 240px)
    m_step, M_step = 48.0, 240.0
    mg = np.maximum(
        np.clip(1.0 - np.minimum(xx % m_step, m_step - (xx % m_step)) / 1.1, 0.0, 1.0),
        np.clip(1.0 - np.minimum(yy % m_step, m_step - (yy % m_step)) / 1.1, 0.0, 1.0),
    )
    Mg = np.maximum(
        np.clip(1.0 - np.minimum(xx % M_step, M_step - (xx % M_step)) / 1.4, 0.0, 1.0),
        np.clip(1.0 - np.minimum(yy % M_step, M_step - (yy % M_step)) / 1.4, 0.0, 1.0),
    )
    b3 += (mg * 6.5 + Mg * 15.0)[..., None] * np.array([0.45, 0.78, 1.0], dtype=np.float32)

    # Subtle sweeping LiDAR scan sector (soft radar cone sweeping toward upper-right)
    sweep_diff = (ang3 - (-0.42)) % (2.0 * np.pi)
    sweep = np.where((sweep_diff < 1.15) & (rc3 > 220.0) & (rc3 < 1340.0), np.exp(-sweep_diff * 2.8) * np.exp(-((rc3 / 1180.0) ** 2)), 0.0)
    b3 += (sweep * 34.0)[..., None] * np.array([0.22, 0.65, 1.0], dtype=np.float32)

    # Concentric polar LiDAR range rings (analytical AA)
    for r_ring, alpha_r, dashed in [
        (360.0, 26.0, False),
        (580.0, 22.0, False),
        (820.0, 19.0, True),
        (1080.0, 15.0, False),
        (1340.0, 12.0, True),
    ]:
        rd_c = np.abs(rc3 - r_ring)
        line_r = np.clip(1.0 - (rd_c - 0.8) / 1.2, 0.0, 1.0)
        if dashed:
            dash_m = (np.sin(ang3 * 36.0) > 0.0).astype(np.float32)
            line_r *= dash_m
        b3 += (line_r * alpha_r)[..., None] * np.array([0.48, 0.82, 1.0], dtype=np.float32)

    # 30-degree radial spokes outside center symbol
    spoke_a = np.abs(np.sin(ang3 * 6.0)) * rc3
    spokes = np.clip(1.0 - spoke_a / 1.4, 0.0, 1.0) * ((rc3 > 360.0) & (rc3 < 1340.0)).astype(np.float32)
    b3 += (spokes * 14.0)[..., None] * np.array([0.45, 0.78, 1.0], dtype=np.float32)

    # Precision X / Y hairline axes + ruler ticks
    ax_x = np.clip(1.0 - np.abs(yy - cy3) / 1.35, 0.0, 1.0) * (np.abs(xx - cx3) > 300.0).astype(np.float32)
    ax_y = np.clip(1.0 - np.abs(xx - cx3) / 1.35, 0.0, 1.0) * (np.abs(yy - cy3) > 300.0).astype(np.float32)
    b3 += (np.maximum(ax_x, ax_y) * 20.0)[..., None] * np.array([0.55, 0.86, 1.0], dtype=np.float32)

    # Simulated LiDAR point-cloud detections along two crisp organic scan contours
    rng = np.random.default_rng(42)
    for k_arc, (a0, a1, r_base, r_amp, n_pts, col_p) in enumerate([
        (-1.15, 0.35, 760.0, 95.0, 44, (74, 186, 255)),
        (2.05, 3.35, 860.0, 110.0, 38, (255, 146, 56)),
    ]):
        thetas = np.linspace(a0, a1, n_pts)
        radii = r_base + r_amp * np.sin(thetas * 3.1 + k_arc) + rng.normal(0.0, 10.0, size=n_pts)
        for th, rr in zip(thetas, radii):
            px_p = cx3 + rr * np.cos(th)
            py_p = cy3 + rr * np.sin(th)
            if 120 < px_p < W - 120 and 120 < py_p < H - 120:
                x0i, x1i = int(px_p) - 24, int(px_p) + 25
                y0i, y1i = int(py_p) - 24, int(py_p) + 25
                sub_d = np.sqrt((xx[y0i:y1i, x0i:x1i] - px_p) ** 2 + (yy[y0i:y1i, x0i:x1i] - py_p) ** 2)
                pt_g = np.clip(1.0 - (sub_d - 2.6) / 1.6, 0.0, 1.0) * 0.9 + np.exp(-((sub_d / 11.0) ** 2)) * 0.32
                b3[y0i:y1i, x0i:x1i] += pt_g[..., None] * np.array(col_p, dtype=np.float32)

    # Subtle glowing radar origin aura behind robot head
    orig_aura = np.exp(-((rc3 / 440.0) ** 2)) * 0.24
    b3 += orig_aura[..., None] * np.array([30, 130, 255], dtype=np.float32)

    wp3 = Image.fromarray(np.clip(b3, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    # Crisp pure-vector Robot Head Symbol centered at LiDAR origin (base_link)
    sym3_size = 640
    sym3 = robot_sym.resize((sym3_size, sym3_size), Image.Resampling.LANCZOS)
    s3x, s3y = int(cx3 - sym3_size / 2), int(cy3 - sym3_size / 2 - 18)
    s3_a = sym3.split()[3]
    sh3_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh3_layer.paste(Image.new("RGBA", (sym3_size, sym3_size), (4, 10, 26, 140)), (s3x, s3y + 18), s3_a.filter(ImageFilter.GaussianBlur(24)))
    wp3 = Image.alpha_composite(wp3, sh3_layer)
    wp3.paste(sym3, (s3x, s3y), sym3)

    # Blueprint corner L-brackets + crisp CAD monospace telemetry labels
    wd3 = ImageDraw.Draw(wp3)
    m_in, brk = 86, 44
    bcol = (115, 195, 255, 145)
    for (bx, by, sx, sy) in [
        (m_in, m_in, 1, 1),
        (W - m_in, m_in, -1, 1),
        (m_in, H - m_in, 1, -1),
        (W - m_in, H - m_in, -1, -1),
    ]:
        wd3.rectangle([min(bx, bx + sx * brk), by - 1, max(bx, bx + sx * brk), by + 1], fill=bcol)
        wd3.rectangle([bx - 1, min(by, by + sy * brk), bx + 1, max(by, by + sy * brk)], fill=bcol)

    try:
        fnt_cad = ImageFont.truetype(FONT_MONO_PATH, 24)
        fnt_bp_title = ImageFont.truetype(FONT_BOLD_PATH, 66)
        fnt_bp_sub = ImageFont.truetype(FONT_MONO_PATH, 26)
    except Exception:
        fnt_cad = fnt_bp_title = fnt_bp_sub = ImageFont.load_default()

    wd3.text((m_in + 22, m_in + 16), "APRL // AUTONOMY AND PERCEPTUAL ROBOTICS LAB", font=fnt_cad, fill=(140, 206, 255, 175))
    tr_txt = "LIDAR-SLAM RETICLE · DGIST · 4K 3840x2160"
    tr_w = wd3.textbbox((0, 0), tr_txt, font=fnt_cad)[2]
    wd3.text((W - m_in - 22 - tr_w, m_in + 16), tr_txt, font=fnt_cad, fill=(140, 206, 255, 160))
    wd3.text((m_in + 22, H - m_in - 42), "ORIGIN: /base_link   [0.00, 0.00, 0.00]", font=fnt_cad, fill=(140, 206, 255, 150))
    br_txt = "SCALE 1:1  ·  STATUS: NOMINAL"
    br_w = wd3.textbbox((0, 0), br_txt, font=fnt_cad)[2]
    wd3.text((W - m_in - 22 - br_w, H - m_in - 42), br_txt, font=fnt_cad, fill=(255, 168, 86, 175))

    # Centered clean APRL + full official lab name framed between r=360 and r=580 rings
    draw_tracked_centered(wd3, int(cy3 + 404), "APRL", fnt_bp_title, (242, 248, 255, 240), tracking=20.0)
    draw_tracked_centered(wd3, int(cy3 + 492), FULL_LAB_UPPER, fnt_bp_sub, (124, 198, 255, 195), tracking=3.5)
    wp3_rgb = wp3.convert("RGB")
    wp3_rgb.save(DIG_DIR / "APRL_wallpaper_03_lidar_blueprint_4K.png", optimize=True)
    wp3_rgb.resize((800, 450), Image.Resampling.LANCZOS).save(THUMB_DIR / "wp_03_lidar_blueprint.jpg", quality=92, optimize=True)

    # -----------------------------------------------------------------------
    # 4K Wallpaper #04 — OLED Stealth Minimal (Night Coding Ultra-Dark)
    # -----------------------------------------------------------------------
    cx4, cy4 = W * 0.5, H * 0.455
    rc4 = np.sqrt(((xx - cx4) / (W * 0.42)) ** 2 + ((yy - cy4) / (H * 0.48)) ** 2)
    # True deep OLED obsidian base with gentle center radial warmth
    b4 = np.full((H, W, 3), np.array([5.0, 7.0, 13.0], dtype=np.float32), dtype=np.float32)
    b4 += np.exp(-(rc4 ** 2) * 2.2)[..., None] * np.array([18.0, 26.0, 52.0], dtype=np.float32)
    # Warm subtle amber-yellow glow centered softly behind the robot visor eyes & antenna
    r_eye_g = np.sqrt(((xx - cx4) / 360.0) ** 2 + ((yy - (cy4 + 18.0)) / 310.0) ** 2)
    b4 += np.exp(-(r_eye_g ** 2) * 1.4)[..., None] * np.array([255.0, 140.0, 32.0], dtype=np.float32) * 0.16

    # Ultra-subtle concentric halo ring strictly framing center robot emblem
    r4_px = np.sqrt((xx - cx4) ** 2 + (yy - cy4) ** 2)
    ring4 = np.exp(-((np.abs(r4_px - 348.0) / 1.5) ** 2)) * 0.16
    b4 += ring4[..., None] * np.array([120.0, 172.0, 255.0], dtype=np.float32)

    wp4 = Image.fromarray(np.clip(b4, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    sym4_size = 520
    sym4 = robot_sym.resize((sym4_size, sym4_size), Image.Resampling.LANCZOS)
    s4x, s4y = int(cx4 - sym4_size / 2), int(cy4 - sym4_size / 2 - 8)

    # Emissive soft warm yellow glow around eyes & antenna (extract bright yellow pixels of symbol!)
    sym4_arr = np.array(sym4).astype(np.float32)
    yellow_emit = ((sym4_arr[:, :, 0] > 235) & (sym4_arr[:, :, 1] > 185) & (sym4_arr[:, :, 2] < 110) & (sym4_arr[:, :, 3] > 200))
    emit_img = np.zeros((sym4_size, sym4_size, 4), dtype=np.uint8)
    emit_img[yellow_emit] = [255, 204, 68, 170]
    emit_pil = Image.fromarray(emit_img, mode="RGBA").filter(ImageFilter.GaussianBlur(26))
    emit_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    emit_layer.paste(emit_pil, (s4x, s4y), emit_pil)
    wp4 = Image.alpha_composite(wp4, emit_layer)

    wp4.paste(sym4, (s4x, s4y), sym4)

    # Minimalist APRL + official full lab name + crisp cobalt/orange accent underline below halo ring
    wd4 = ImageDraw.Draw(wp4)
    draw_tracked_centered(wd4, int(cy4 + 400), "APRL", fnt_aprl_mid, (236, 242, 255, 232), tracking=16.0)
    draw_tracked_centered(wd4, int(cy4 + 476), FULL_LAB_UPPER, fnt_sub_sm, (176, 190, 218, 175), tracking=5.0)
    bar_w, bar_y = 160, int(cy4 + 532)
    bx0 = (W - bar_w) // 2
    wd4.rectangle([bx0, bar_y, bx0 + int(bar_w * 0.56), bar_y + 4], fill=(30, 124, 248, 225))
    wd4.rectangle([bx0 + int(bar_w * 0.56), bar_y, bx0 + bar_w, bar_y + 4], fill=(255, 122, 26, 235))
    wp4_rgb = wp4.convert("RGB")
    wp4_rgb.save(DIG_DIR / "APRL_wallpaper_04_oled_minimal_4K.png", optimize=True)
    wp4_rgb.resize((800, 450), Image.Resampling.LANCZOS).save(THUMB_DIR / "wp_04_oled_minimal.jpg", quality=92, optimize=True)

    # -----------------------------------------------------------------------
    # 4K Wallpaper #05 — Pop Splatter 2D (Editorial Graphic Art Charcoal)
    # -----------------------------------------------------------------------
    t5 = np.clip((xx / W) * 0.45 + (yy / H) * 0.55, 0.0, 1.0)
    b5 = np.array([18, 22, 36], dtype=np.float32) * (1.0 - t5[..., None]) + np.array([28, 34, 54], dtype=np.float32) * t5[..., None]

    # Subtle Swiss dot-grid texture
    d5_step = 56.0
    d5_r = np.sqrt(np.minimum(xx % d5_step, d5_step - (xx % d5_step)) ** 2 + np.minimum(yy % d5_step, d5_step - (yy % d5_step)) ** 2)
    dot5 = np.clip(1.0 - (d5_r - 1.5) / 1.1, 0.0, 1.0) * 14.0
    b5 += dot5[..., None]

    # Subtle ambient glow behind 2D artwork (cobalt left, warm yellow/orange right)
    d5_b = np.sqrt(((xx - W * 0.36) / (W * 0.32)) ** 2 + ((yy - H * 0.52) / (H * 0.46)) ** 2)
    d5_y = np.sqrt(((xx - W * 0.64) / (W * 0.30)) ** 2 + ((yy - H * 0.48) / (H * 0.44)) ** 2)
    b5 += np.exp(-(d5_b ** 2) * 2.1)[..., None] * np.array([30, 124, 248], dtype=np.float32) * 0.16
    b5 += np.exp(-(d5_y ** 2) * 2.1)[..., None] * np.array([255, 160, 42], dtype=np.float32) * 0.13

    # Crisp anti-aliased editorial diagonal brand-color stripes tucked cleanly into top-left & bottom-right corners
    diag_tl = xx + yy  # constant along -45 deg lines near top-left corner
    diag_br = (W - xx) + (H - yy)  # near bottom-right corner

    def add_diag_stripe(buf, coord_field, c_min, c_max, rgb_s, alpha_s=0.92):
        # Analytical 2px AA on stripe edges
        in_lo = np.clip((coord_field - c_min) / 2.2, 0.0, 1.0)
        in_hi = np.clip((c_max - coord_field) / 2.2, 0.0, 1.0)
        m = np.minimum(in_lo, in_hi) * alpha_s
        buf[:] = buf * (1.0 - m[..., None]) + np.array(rgb_s, dtype=np.float32) * m[..., None]

    # Top-left corner pop stripes
    add_diag_stripe(b5, diag_tl, 0.0, 220.0, (30, 124, 248), 0.90)
    add_diag_stripe(b5, diag_tl, 250.0, 340.0, (255, 122, 26), 0.90)
    add_diag_stripe(b5, diag_tl, 370.0, 412.0, (255, 201, 60), 0.88)
    # Bottom-right corner pop stripes
    add_diag_stripe(b5, diag_br, 0.0, 220.0, (255, 122, 26), 0.90)
    add_diag_stripe(b5, diag_br, 250.0, 340.0, (244, 78, 119), 0.90)
    add_diag_stripe(b5, diag_br, 370.0, 412.0, (30, 124, 248), 0.88)

    wp5 = Image.fromarray(np.clip(b5, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    l5_size = 1360
    l5_res = logo2d.resize((l5_size, l5_size), Image.Resampling.LANCZOS)
    p5x, p5y = (W - l5_size) // 2, (H - l5_size) // 2 - 42
    l5_a = l5_res.split()[3]
    sh5_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sh5_layer.paste(Image.new("RGBA", (l5_size, l5_size), (5, 7, 16, 145)), (p5x, p5y + 20), l5_a.filter(ImageFilter.GaussianBlur(26)))
    wp5 = Image.alpha_composite(wp5, sh5_layer)
    wp5.paste(l5_res, (p5x, p5y), l5_res)

    wd5 = ImageDraw.Draw(wp5)
    draw_tracked_centered(wd5, H - 144, FULL_LAB_UPPER, fnt_sub, (224, 232, 248, 192), tracking=6.5)
    wp5_rgb = wp5.convert("RGB")
    wp5_rgb.save(DIG_DIR / "APRL_wallpaper_05_pop_2d_dark_4K.png", optimize=True)
    wp5_rgb.resize((800, 450), Image.Resampling.LANCZOS).save(THUMB_DIR / "wp_05_pop_2d_dark.jpg", quality=92, optimize=True)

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
    lk = lockup_light.resize((520, 141), Image.Resampling.LANCZOS)
    zb.paste(lk, (72, 58), lk)
    # Subtle thin bottom accent bar
    zbd = ImageDraw.Draw(zb)
    zbd.rectangle([0, ZH - 12, int(ZW * 0.72), ZH], fill=(30, 124, 248, 220))
    zbd.rectangle([int(ZW * 0.72), ZH - 12, ZW, ZH], fill=(255, 122, 26, 235))
    zb_rgb = zb.convert("RGB")
    zb_rgb.save(DIG_DIR / "APRL_zoom_bg_FHD_1920x1080.png", optimize=True)
    zb_rgb.resize((800, 450), Image.Resampling.LANCZOS).save(THUMB_DIR / "wp_06_zoom_bg_fhd.jpg", quality=92, optimize=True)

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
