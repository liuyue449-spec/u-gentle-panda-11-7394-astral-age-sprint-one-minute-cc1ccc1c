#!/usr/bin/env python3
"""Astral Age Sprint — build the pilot video from scratch.

Everything in the video is made here with numpy + Pillow + ffmpeg: nebula
skies, starfields, chrome geometry, glowing sigils and the hooded traveller.
No stock footage, no borrowed art, music or characters. The soundtrack is
synthesised sample by sample in make_audio().

Story (8 shots, 7.5 s of screen time each, slow push-in, crossfades):
  1. First light — the hooded traveller on a dune under a ringed planet.
  2. The sigil wakes — traveller raises a hand; a giant sigil ignites.
  3. Crystal valley — the traveller walks between glowing crystal spires.
  4. Chrome orbs — floating chrome spheres over a neon grid horizon.
  5. The portal — a great mandala gate opens; the traveller stands before it.
  6. Aurora river — ribbons of light over a star sea; traveller on a rock.
  7. The small star — close-up: cupped hands holding a newborn star.
  8. Return — the same dune as shot 1, now at dawn; the traveller is back,
     the sigil glowing on the cloak. The opening is remembered by the end.

Outputs, in this directory:
  scenes/scene-0.png ... scene-7.png   the eight shots (1080x1920)
  audio.wav                            original synth-pad soundtrack
  video.mp4                            1080x1920, H.264 + AAC, 58.4 s

Run:  python3 generate_video.py
Needs: python3 + numpy + Pillow, ffmpeg/ffprobe on PATH.
"""

import math
import os
import subprocess
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 1080, 1920
HERE = os.path.dirname(os.path.abspath(__file__))
SCENES = os.path.join(HERE, "scenes")
FPS = 30
SCENE_LEN = 8.0          # seconds each still is held (incl. fade overlap)
XFADE = 0.8              # crossfade seconds between shots
N_SCENES = 8
DURATION = N_SCENES * SCENE_LEN - (N_SCENES - 1) * XFADE   # 58.4 s


# ---------------------------------------------------------------- helpers
def hx(h):
    """'#rrggbb' -> (r, g, b) floats 0..1."""
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def vgrad(top, bottom):
    """Vertical gradient, HxWx3 float array."""
    t = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    a = np.array(hx(top), dtype=np.float32)
    b = np.array(hx(bottom), dtype=np.float32)
    return a + (b - a) * t


def screen(a, b):
    """Screen blend of two float images."""
    return 1.0 - (1.0 - a) * (1.0 - b)


def to_img(arr):
    arr = np.clip(arr, 0, 1)
    return Image.fromarray((arr * 255).astype(np.uint8), "RGB")


def from_img(img):
    return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


def add_blob(img, cx, cy, rx, ry, color, strength):
    """Soft elliptical glow blob, screen-blended in."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
    blob = np.zeros((H, W, 3), dtype=np.float32)
    blob[:] = np.array(hx(color), dtype=np.float32)
    return screen(img, blob * (g * strength)[..., None])


def grain(img, rng, amount=0.05, cell=6):
    """Fine airbrush grain: low-res noise, upscaled, added faintly."""
    small = rng.random((H // cell, W // cell, 1)).astype(np.float32)
    big = np.asarray(
        Image.fromarray((small[:, :, 0] * 255).astype(np.uint8))
        .resize((W, H), Image.BICUBIC), dtype=np.float32) / 255.0
    return np.clip(img + (big[..., None] - 0.5) * amount, 0, 1)


def nebula(img, rng, blobs):
    for (cx, cy, rx, ry, color, s) in blobs:
        img = add_blob(img, cx, cy, rx, ry, color, s)
    return grain(img, rng, 0.045)


def stars(img, rng, n=420, bright=14):
    """Starfield drawn on a layer, screen-blended, with a few flares."""
    layer = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(layer)
    xs = rng.integers(0, W, n)
    ys = rng.integers(0, H, n)
    for x, y in zip(xs, ys):
        b = rng.random()
        r = 1 if b < 0.8 else 2
        v = int(120 + 135 * rng.random())
        tint = rng.choice([(255, 255, 255), (200, 220, 255), (255, 230, 200)])
        c = tuple(min(255, int(v * t / 255) + 40) for t in tint)
        d.ellipse([x - r, y - r, x + r, y + r], fill=c)
    for _ in range(bright):
        x, y = int(rng.integers(60, W - 60)), int(rng.integers(60, H - 60))
        L = int(rng.integers(10, 26))
        c = (255, 255, 255)
        d.line([x - L, y, x + L, y], fill=c, width=1)
        d.line([x, y - L, x, y + L], fill=c, width=1)
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=c)
    layer = layer.filter(ImageFilter.GaussianBlur(0.6))
    return screen(img, from_img(layer))


def glow_layer(draw_fn, blur=18, strength=1.0):
    """Draw on a black layer, blur it, return as float image (screen-ready)."""
    layer = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(layer)
    draw_fn(d)
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    return from_img(layer) * strength


def ringed_planet(d, cx, cy, r, base, bands, ring_color):
    """A banded planet with a flat ring: back arc, disc, front arc."""
    # back half of the ring
    d.arc([cx - r * 1.9, cy - r * 0.42, cx + r * 1.9, cy + r * 0.42],
          start=180, end=360, fill=ring_color, width=10)
    d.arc([cx - r * 1.7, cy - r * 0.36, cx + r * 1.7, cy + r * 0.36],
          start=180, end=360, fill=ring_color, width=4)
    # disc with horizontal bands
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=base)
    for (frac, col) in bands:
        y0 = cy - r + 2 * r * frac
        d.chord([cx - r, cy - r, cx + r, cy + r],
                start=0, end=360, fill=col)
        d.rectangle([cx - r, y0 - 3, cx + r, y0 + 3], fill=col)
    # front half of the ring
    d.arc([cx - r * 1.9, cy - r * 0.42, cx + r * 1.9, cy + r * 0.42],
          start=0, end=180, fill=ring_color, width=10)
    d.arc([cx - r * 1.7, cy - r * 0.36, cx + r * 1.7, cy + r * 0.36],
          start=0, end=180, fill=ring_color, width=4)


def dune(img, y_base, amp, color, rim):
    """A smooth dune ridge across the frame with a lit top edge."""
    layer = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(layer)
    xs = np.arange(0, W + 1, 4)
    ys = y_base + amp * np.sin(xs / W * math.pi * 1.6 + 0.4) \
        + amp * 0.35 * np.sin(xs / W * math.pi * 3.1)
    pts = [(float(x), float(y)) for x, y in zip(xs, ys)]
    d.polygon(pts + [(W, H), (0, H)], fill=color)
    edge = Image.new("RGB", (W, H), (0, 0, 0))
    e = ImageDraw.Draw(edge)
    e.line(pts, fill=rim, width=5)
    edge = edge.filter(ImageFilter.GaussianBlur(3))
    ground = from_img(layer)
    out = np.where((ground > 0)[..., 0:1], ground, img)
    return screen(out, from_img(edge))


# ------------------------------------------------------------- characters
def traveller_layer(cx, feet_y, h, rim, arm="down", cloak="#0b0b1e"):
    """Hooded traveller silhouette on its own layer (RGBA).

    arm: 'down' | 'raised' (one arm lifted to the sky) | 'cupped'
    (both hands together, holding light — used for the close-up).
    """
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    rim_rgb = tuple(int(v * 255) for v in hx(rim))
    cloak_rgb = tuple(int(v * 255) for v in hx(cloak))
    u = h / 100.0  # unit
    top = feet_y - h
    # rim light: same shapes, offset, drawn first in rim colour
    ox, oy = -7, -5
    rim_col = rim_rgb + (255,)
    cloak_col = cloak_rgb + (255,)
    # cloak body: shoulders -> flared hem
    body = [(cx - 13 * u + ox, top + 16 * u + oy),
            (cx + 13 * u + ox, top + 16 * u + oy),
            (cx + 11 * u + ox, top + 55 * u + oy),
            (cx + 19 * u + ox, feet_y + oy),
            (cx - 19 * u + ox, feet_y + oy),
            (cx - 11 * u + ox, top + 55 * u + oy)]
    d.polygon(body, fill=rim_col)
    d.ellipse([cx - 11 * u + ox, top - 2 * u + oy,
               cx + 11 * u + ox, top + 20 * u + oy], fill=rim_col)
    if arm == "raised":
        d.polygon([(cx + 8 * u + ox, top + 20 * u + oy),
                   (cx + 30 * u + ox, top - 14 * u + oy),
                   (cx + 34 * u + ox, top - 8 * u + oy),
                   (cx + 14 * u + ox, top + 30 * u + oy)], fill=rim_col)
    if arm == "cupped":
        d.ellipse([cx - 16 * u + ox, top + 42 * u + oy,
                   cx + 16 * u + ox, top + 66 * u + oy], fill=rim_col)
    rim_img = layer.filter(ImageFilter.GaussianBlur(9))
    # solid cloak on top
    layer2 = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d2 = ImageDraw.Draw(layer2)
    body = [(x - ox, y - oy) for (x, y) in body]
    d2.polygon(body, fill=cloak_col)
    d2.ellipse([cx - 11 * u, top - 2 * u, cx + 11 * u, top + 20 * u],
               fill=cloak_col)
    if arm == "raised":
        d2.polygon([(cx + 8 * u, top + 20 * u),
                    (cx + 30 * u, top - 14 * u),
                    (cx + 34 * u, top - 8 * u),
                    (cx + 14 * u, top + 30 * u)], fill=cloak_col)
        d2.ellipse([cx + 28 * u, top - 18 * u, cx + 36 * u, top - 10 * u],
                   fill=cloak_col)
    if arm == "cupped":
        d2.ellipse([cx - 16 * u, top + 42 * u, cx + 16 * u, top + 66 * u],
                   fill=cloak_col)
    # face void: deeper shadow inside the hood, two star glints for eyes
    fx, fy = cx, top + 9 * u
    d2.ellipse([fx - 6.5 * u, fy - 5 * u, fx + 6.5 * u, fy + 6 * u],
               fill=(2, 2, 8, 255))
    eye = (255, 240, 190, 255)
    d2.ellipse([fx - 3.4 * u, fy - 0.8 * u, fx - 1.4 * u, fy + 1.2 * u],
               fill=eye)
    d2.ellipse([fx + 1.4 * u, fy - 0.8 * u, fx + 3.4 * u, fy + 1.2 * u],
               fill=eye)
    out = Image.alpha_composite(rim_img, layer2)
    return out


def add_traveller(img, cx, feet_y, h, rim, arm="down"):
    layer = traveller_layer(cx, feet_y, h, rim, arm)
    base = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8), "RGB")
    base = base.convert("RGBA")
    base.alpha_composite(layer)
    return from_img(base.convert("RGB"))


def sigil_layer(cx, cy, r, color, with_triangle=True):
    """Concentric glowing sigil: rings, ticks, inner star."""
    layer = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=7)
    d.ellipse([cx - r * 0.78, cy - r * 0.78, cx + r * 0.78, cy + r * 0.78],
              outline=color, width=3)
    for k in range(24):
        a = k * math.pi / 12
        x0 = cx + math.cos(a) * r * 0.86
        y0 = cy + math.sin(a) * r * 0.86
        x1 = cx + math.cos(a) * r * (1.0 if k % 2 == 0 else 0.94)
        y1 = cy + math.sin(a) * r * (1.0 if k % 2 == 0 else 0.94)
        d.line([x0, y0, x1, y1], fill=color, width=4)
    if with_triangle:
        pts = []
        for k in range(3):
            a = -math.pi / 2 + k * 2 * math.pi / 3
            pts.append((cx + math.cos(a) * r * 0.62,
                        cy + math.sin(a) * r * 0.62))
        d.polygon(pts, outline=color, width=5)
        d.ellipse([cx - r * 0.14, cy - r * 0.14, cx + r * 0.14, cy + r * 0.14],
                  fill=color)
    for k in range(8):
        a = k * math.pi / 4 + 0.2
        x = cx + math.cos(a) * r * 0.5
        y = cy + math.sin(a) * r * 0.5
        d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=color)
    return layer


def chrome_orb(cx, cy, r, rng):
    """A chrome sphere with a neon reflection band, as a float image."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = (xx - cx) / r
    dy = (yy - cy) / r
    dist = np.sqrt(dx ** 2 + dy ** 2)
    mask = (dist <= 1.0).astype(np.float32)
    # shading: bright upper-left, dark lower-right, horizon band
    shade = np.clip(0.85 - 0.55 * (dx + dy) * 0.7, 0.05, 1.0)
    band = np.exp(-((dy - 0.15) ** 2) / 0.02) * 0.9
    tint = np.zeros((H, W, 3), dtype=np.float32)
    tint[..., 0] = 0.75 + 0.25 * np.clip(1 - dist, 0, 1)
    tint[..., 1] = 0.80 + 0.20 * np.clip(1 - dist, 0, 1)
    tint[..., 2] = 1.0
    orb = tint * shade[..., None] + np.array([0.2, 0.9, 1.0]) * band[..., None]
    glow = np.exp(-((dist - 1.0) ** 2) / 0.08) * 0.35
    glow_img = np.zeros((H, W, 3), dtype=np.float32)
    glow_img[:] = np.array([0.3, 0.8, 1.0])
    return orb * mask[..., None] + glow_img * glow[..., None] * (1 - mask[..., None])


def crystal(img, x, y_base, w, h, color, edge):
    """One translucent crystal spire with a bright edge."""
    color_rgb = tuple(int(v * 255) for v in hx(color))
    edge_rgb = tuple(int(v * 255) for v in hx(edge))
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    tip = (x, y_base - h)
    pts = [(x - w, y_base), (x - w * 0.55, y_base - h * 0.62),
           tip, (x + w * 0.55, y_base - h * 0.62), (x + w, y_base)]
    d.polygon(pts, fill=color_rgb + (150,))
    d.line([tip, (x - w, y_base)], fill=edge_rgb + (255,), width=5)
    d.line([tip, (x + w, y_base)], fill=edge_rgb + (255,), width=3)
    base = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8), "RGB")
    base = base.convert("RGBA")
    base.alpha_composite(layer.filter(ImageFilter.GaussianBlur(1)))
    out = from_img(base.convert("RGB"))
    glow = glow_layer(lambda dd: dd.polygon(pts, outline=edge_rgb, width=6),
                      blur=14, strength=0.8)
    return screen(out, glow)


# ----------------------------------------------------------------- scenes
def scene_1(rng):
    """First light: traveller on a dune under a ringed planet."""
    img = vgrad("#1b0f3c", "#3d1a5e")
    img = nebula(img, rng, [
        (250, 420, 420, 300, "#ff5ea8", 0.55),
        (850, 300, 380, 260, "#37c8ff", 0.5),
        (540, 700, 500, 300, "#8a5cff", 0.35)])
    img = stars(img, rng)
    glow = glow_layer(
        lambda d: ringed_planet(d, 540, 560, 210, "#e8b7ff",
                                [(0.3, "#c98cff"), (0.62, "#ff9ad5")],
                                (255, 170, 220)),
        blur=22, strength=0.9)
    img = screen(img, glow)
    layer = Image.new("RGB", (W, H), (0, 0, 0))
    ringed_planet(ImageDraw.Draw(layer), 540, 560, 210, "#e8b7ff",
                  [(0.3, "#c98cff"), (0.62, "#ff9ad5")], (255, 170, 220))
    img = np.where((from_img(layer) > 0)[..., 0:1], from_img(layer), img)
    img = dune(img, 1560, 60, "#12082a", "#ff9ad5")
    img = add_traveller(img, 540, 1560, 620, "#ffd9a0")
    return img


def scene_2(rng):
    """The sigil wakes: raised hand, giant sigil igniting in the sky."""
    img = vgrad("#04122e", "#0e2a52")
    img = nebula(img, rng, [
        (540, 500, 520, 340, "#19d3ff", 0.5),
        (200, 900, 400, 300, "#7a5cff", 0.4),
        (900, 1000, 380, 260, "#ff7ad9", 0.35)])
    img = stars(img, rng)
    sig = sigil_layer(540, 620, 300, (140, 240, 255))
    img = screen(img, from_img(sig.filter(ImageFilter.GaussianBlur(16))) * 0.9)
    img = screen(img, from_img(sig) * 0.9)
    img = dune(img, 1620, 50, "#071026", "#7fe7ff")
    img = add_traveller(img, 540, 1620, 640, "#9fefff", arm="raised")
    # beam from the raised hand to the sigil
    beam = glow_layer(
        lambda d: d.line([575, 1000, 540, 700], fill=(180, 240, 255), width=10),
        blur=12, strength=0.8)
    return screen(img, beam)


def scene_3(rng):
    """Crystal valley: the traveller walks between glowing spires."""
    img = vgrad("#0a2a33", "#123a4d")
    img = nebula(img, rng, [
        (300, 350, 420, 280, "#ff8fb0", 0.45),
        (800, 300, 400, 260, "#4dffc8", 0.45),
        (540, 800, 500, 320, "#b678ff", 0.3)])
    img = stars(img, rng)
    img = dune(img, 1640, 45, "#081a24", "#8affd8")
    for (x, yb, w, h, col, edge) in [
            (180, 1640, 90, 700, "#1de0c8", "#a5ffe9"),
            (360, 1640, 70, 950, "#ff7ad9", "#ffd0f0"),
            (760, 1640, 80, 880, "#37c8ff", "#cfeeff"),
            (930, 1640, 95, 640, "#b678ff", "#e2ccff")]:
        img = crystal(img, x, yb, w, h, col, edge)
    img = add_traveller(img, 540, 1640, 560, "#a5ffe9")
    return img


def scene_4(rng):
    """Chrome orbs over a neon grid horizon."""
    img = vgrad("#2b0a4d", "#0d0218")
    img = nebula(img, rng, [
        (540, 420, 560, 300, "#ff6a3d", 0.5),
        (200, 700, 380, 260, "#8a5cff", 0.4),
        (880, 650, 360, 240, "#ff5ea8", 0.35)])
    img = stars(img, rng)
    # neon grid horizon
    grid = Image.new("RGB", (W, H), (0, 0, 0))
    g = ImageDraw.Draw(grid)
    for k in range(1, 12):
        y = 1180 + int(620 * (k / 12) ** 2)
        g.line([0, y, W, y], fill=(255, 90, 180), width=2)
    for k in range(-8, 9):
        g.line([540 + k * 70, 1180, 540 + k * 260, H],
               fill=(120, 80, 255), width=2)
    img = screen(img, from_img(grid.filter(ImageFilter.GaussianBlur(1.5))) * 0.9)
    img = screen(img, chrome_orb(300, 700, 150, rng))
    img = screen(img, chrome_orb(790, 560, 190, rng))
    img = screen(img, chrome_orb(560, 950, 110, rng))
    img = dune(img, 1660, 40, "#0d0218", "#ff5ea8")
    img = add_traveller(img, 540, 1660, 600, "#ffb37a", arm="raised")
    return img


def scene_5(rng):
    """The portal: a great mandala gate opens before the traveller."""
    img = vgrad("#160a33", "#3d1150")
    img = nebula(img, rng, [
        (540, 600, 540, 360, "#ffd166", 0.45),
        (220, 400, 380, 260, "#ff5ea8", 0.4),
        (880, 380, 380, 260, "#37c8ff", 0.4)])
    img = stars(img, rng)
    # mandala: concentric rings + petals
    mand = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(mand)
    cx, cy, r = 540, 780, 380
    for rr, wd in [(380, 6), (320, 3), (240, 4), (150, 3)]:
        d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr],
                  outline=(255, 210, 120), width=wd)
    for k in range(12):
        a = k * math.pi / 6
        x0 = cx + math.cos(a) * 150
        y0 = cy + math.sin(a) * 150
        x1 = cx + math.cos(a) * 320
        y1 = cy + math.sin(a) * 320
        d.line([x0, y0, x1, y1], fill=(255, 210, 120), width=4)
        d.ellipse([x1 - 8, y1 - 8, x1 + 8, y1 + 8], fill=(255, 230, 170))
    d.ellipse([cx - 90, cy - 90, cx + 90, cy + 90], fill=(255, 240, 200))
    img = screen(img, from_img(mand.filter(ImageFilter.GaussianBlur(18))) * 0.95)
    img = screen(img, from_img(mand) * 0.85)
    # light rays
    rays = glow_layer(
        lambda dd: [dd.line([cx + math.cos(a) * 120, cy + math.sin(a) * 120,
                             cx + math.cos(a) * 900, cy + math.sin(a) * 900],
                            fill=(255, 220, 150), width=6)
                    for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)],
        blur=10, strength=0.5)
    img = screen(img, rays)
    img = dune(img, 1640, 45, "#100624", "#ffd166")
    img = add_traveller(img, 540, 1640, 620, "#ffe9a8")
    return img


def scene_6(rng):
    """Aurora river: ribbons of light over a star sea."""
    img = vgrad("#02101f", "#062a3a")
    img = nebula(img, rng, [
        (300, 500, 420, 280, "#19d3ff", 0.4),
        (800, 400, 400, 260, "#4dffc8", 0.4)])
    img = stars(img, rng, n=520)
    # aurora ribbons: gaussian bands along sine curves
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rib = np.zeros((H, W, 3), dtype=np.float32)
    for (base, amp, lam, ph, col, s) in [
            (520, 130, 700, 0.0, "#4dffc8", 0.55),
            (700, 160, 900, 1.2, "#37c8ff", 0.5),
            (880, 120, 600, 2.4, "#b678ff", 0.45)]:
        yc = base + amp * np.sin(2 * math.pi * xx / lam + ph)
        g = np.exp(-((yy - yc) / 55) ** 2)
        c = np.array(hx(col), dtype=np.float32)
        rib = rib + g[..., None] * c * s
    img = screen(img, np.clip(rib, 0, 1))
    img = dune(img, 1660, 55, "#04141f", "#4dffc8")
    img = add_traveller(img, 540, 1660, 600, "#9dffd9")
    return img


def scene_7(rng):
    """The small star: close-up, cupped hands holding a newborn star."""
    img = vgrad("#1a0b2e", "#4d1a3d")
    img = nebula(img, rng, [
        (540, 500, 520, 340, "#ffd166", 0.5),
        (250, 900, 400, 280, "#ff5ea8", 0.4),
        (850, 850, 380, 260, "#37c8ff", 0.35)])
    img = stars(img, rng)
    # the traveller first, then the star itself glowing in the cupped hands
    img = add_traveller(img, 540, 1920, 1500, "#ffe9a8", arm="cupped")
    star = glow_layer(
        lambda d: (d.ellipse([485, 1175, 595, 1285], fill=(255, 250, 220)),
                   d.line([540, 1095, 540, 1365], fill=(255, 240, 200), width=8),
                   d.line([455, 1230, 625, 1230], fill=(255, 240, 200), width=8)),
        blur=26, strength=1.0)
    img = screen(img, star)
    return img


def scene_8(rng):
    """Return: the same dune as shot 1, now at dawn; the traveller is back."""
    img = vgrad("#3d1150", "#a83a5e")
    img = nebula(img, rng, [
        (250, 420, 420, 300, "#ff9a5e", 0.6),
        (850, 300, 380, 260, "#ffd166", 0.55),
        (540, 700, 500, 300, "#ff5ea8", 0.4)])
    img = stars(img, rng)
    glow = glow_layer(
        lambda d: ringed_planet(d, 540, 560, 210, "#ffd9a0",
                                [(0.3, "#ffb37a"), (0.62, "#ff8fb0")],
                                (255, 200, 140)),
        blur=22, strength=0.9)
    img = screen(img, glow)
    layer = Image.new("RGB", (W, H), (0, 0, 0))
    ringed_planet(ImageDraw.Draw(layer), 540, 560, 210, "#ffd9a0",
                  [(0.3, "#ffb37a"), (0.62, "#ff8fb0")], (255, 200, 140))
    img = np.where((from_img(layer) > 0)[..., 0:1], from_img(layer), img)
    # sunrise glow on the horizon
    img = add_blob(img, 540, 1560, 700, 220, "#ffd166", 0.5)
    img = dune(img, 1560, 60, "#1a0a2e", "#ffd9a0")
    img = add_traveller(img, 540, 1560, 620, "#ffe9a8")
    # the sigil now glows on the cloak
    sig = sigil_layer(540, 1330, 70, (255, 220, 150), with_triangle=False)
    img = screen(img, from_img(sig.filter(ImageFilter.GaussianBlur(8))) * 0.9)
    return img


SCENES_FN = [scene_1, scene_2, scene_3, scene_4,
             scene_5, scene_6, scene_7, scene_8]


# ------------------------------------------------------------------ audio
def make_audio(path, duration=DURATION, sr=48000):
    """Original synth-pad soundtrack: slow chord pads, star plucks, wind."""
    rng = np.random.default_rng(7)
    n = int(duration * sr)
    t = np.arange(n, dtype=np.float32) / sr
    # chord progression, one chord per quarter of the video (Hz)
    chords = [
        [110.00, 130.81, 164.81, 196.00, 246.94],   # Am9
        [87.31, 110.00, 130.81, 164.81, 196.00],   # Fmaj7
        [130.81, 164.81, 196.00, 246.94, 293.66],  # Cmaj7
        [98.00, 123.47, 146.83, 164.81, 220.00],   # G6
    ]
    chord_len = duration / 4
    mix = np.zeros(n, dtype=np.float32)
    for ci, freqs in enumerate(chords):
        start = ci * chord_len
        end = min(duration, start + chord_len + 3.0)  # 3 s crossfade tail
        i0, i1 = int(start * sr), int(end * sr)
        tt = t[i0:i1] - start
        env = np.minimum(1.0, tt / 2.5) * np.minimum(1.0, (end - start - tt) / 3.0)
        env = np.clip(env, 0, 1) ** 1.5
        pad = np.zeros(i1 - i0, dtype=np.float32)
        for f in freqs:
            for det in (-1.5, 0.0, 1.5):  # gentle chorus detune (cents)
                ff = f * 2 ** (det / 1200.0)
                pad += np.sin(2 * np.pi * ff * tt) * 0.16
                pad += np.sin(2 * np.pi * ff * 2 * tt) * 0.05  # soft octave
        mix[i0:i1] += pad * env
    # star plucks: pentatonic sparkle, quiet, scattered through the video
    penta = [523.25, 587.33, 659.25, 783.99, 880.00, 1046.50]
    for _ in range(46):
        st = rng.uniform(1.0, duration - 2.0)
        f = float(rng.choice(penta)) * float(rng.choice([1.0, 2.0]))
        ln = int(1.6 * sr)
        i0 = int(st * sr)
        i1 = min(n, i0 + ln)
        tt = np.arange(i1 - i0, dtype=np.float32) / sr
        pluck = np.sin(2 * np.pi * f * tt) * np.exp(-tt * 3.0) * 0.10
        mix[i0:i1] += pluck
    # wind: smoothed noise, very quiet, slow swell
    noise = rng.standard_normal(n).astype(np.float32)
    k = np.ones(2048, dtype=np.float32) / 2048
    wind = np.convolve(noise, k, mode="same")
    wind = wind / (np.max(np.abs(wind)) + 1e-9)
    swell = 0.5 + 0.5 * np.sin(2 * np.pi * t / duration * 2)
    mix += wind * 0.05 * swell
    # fades + master level
    fi = int(2.0 * sr)
    mix[:fi] *= np.linspace(0, 1, fi)
    mix[-fi:] *= np.linspace(1, 0, fi)
    mix = mix / (np.max(np.abs(mix)) + 1e-9) * 0.55
    stereo = np.stack([mix, mix], axis=1)
    pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    print(f"wrote {path} ({duration:.1f} s)")


# ------------------------------------------------------------------ video
def build_video():
    os.makedirs(SCENES, exist_ok=True)
    pngs = []
    for i, fn in enumerate(SCENES_FN):
        rng = np.random.default_rng(100 + i)
        img = to_img(fn(rng))
        p = os.path.join(SCENES, f"scene-{i}.png")
        img.save(p)
        pngs.append(p)
        print(f"wrote {p}")
    audio = os.path.join(HERE, "audio.wav")
    make_audio(audio)
    # assemble: slow push-in per shot, 0.8 s crossfades, H.264 + AAC
    filters = []
    for i in range(N_SCENES):
        filters.append(
            f"[{i}:v]zoompan=z='min(zoom+0.00035,1.07)':"
            f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={int(SCENE_LEN * FPS)}:s={W}x{H}:fps={FPS}[v{i}]")
    prev = "v0"
    for i in range(1, N_SCENES):
        off = i * (SCENE_LEN - XFADE)
        filters.append(
            f"[{prev}][v{i}]xfade=transition=fade:duration={XFADE}:"
            f"offset={off:.1f}[x{i}]")
        prev = f"x{i}"
    filters.append(f"[{prev}]format=yuv420p[vout]")
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for p in pngs:
        cmd += ["-loop", "1", "-framerate", str(FPS), "-t", str(SCENE_LEN),
                "-i", p]
    cmd += ["-i", audio, "-filter_complex", ";".join(filters),
            "-map", "[vout]", "-map", f"{N_SCENES}:a",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart",
            "-t", f"{DURATION:.1f}",
            os.path.join(HERE, "video.mp4")]
    print("running:", " ".join(cmd[:6]), "...")
    subprocess.run(cmd, check=True)
    print(f"wrote video.mp4 ({DURATION:.1f} s)")


if __name__ == "__main__":
    build_video()
