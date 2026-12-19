"""Make clean renders look like real scans / phone photos / faded thermal paper.

Each function returns (image, M) where M is the 3x3 matrix taking render
pixels to augmented-image pixels, so word boxes follow along.
"""
from __future__ import annotations

import io
import random

import cv2
import numpy as np
from PIL import Image


def _jpeg(arr, q):
    ok, buf = cv2.imencode(".jpg", arr, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)


def clean(rng, img):
    return img, np.eye(3)


def scan(rng: random.Random, img: Image.Image):
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    h, w = a.shape[:2]
    ang = rng.uniform(-2.5, 2.5)
    R = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    a = cv2.warpAffine(a, R, (w, h), borderValue=(250, 250, 250))
    if rng.random() < 0.6:
        a = cv2.cvtColor(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    a = a * rng.uniform(0.85, 1.0) + rng.uniform(0, 25)
    a += np.random.default_rng(rng.randint(0, 10**9)).normal(0, rng.uniform(2, 10), a.shape)
    if rng.random() < 0.5:
        k = rng.choice([3, 5])
        a = cv2.GaussianBlur(a, (k, k), 0)
    a = np.clip(a, 0, 255).astype(np.uint8)
    a = _jpeg(a, rng.randint(45, 90))
    if rng.random() < 0.3:  # lower resolution scanner, then back up
        s = rng.uniform(0.6, 0.85)
        a = cv2.resize(cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (w, h))
    return Image.fromarray(a), np.vstack([R, [0, 0, 1]])


def phone(rng: random.Random, img: Image.Image):
    a = np.asarray(img.convert("RGB"))
    h, w = a.shape[:2]
    pad = int(max(h, w) * rng.uniform(0.06, 0.18))
    H, W = h + 2 * pad, w + 2 * pad
    # background: desk / table colour with texture
    base = np.array(rng.choice([(120, 85, 55), (60, 60, 65), (170, 160, 150), (40, 45, 60), (140, 110, 80), (200, 200, 205)]), np.float32)
    nrng = np.random.default_rng(rng.randint(0, 10**9))
    bg = np.ones((H, W, 3), np.float32) * base
    tex = cv2.GaussianBlur(nrng.normal(0, 25, (H, W)).astype(np.float32), (0, 0), rng.uniform(2, 8))
    bg += tex[..., None]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    j = lambda: rng.uniform(-0.06, 0.06)
    dst = np.float32([[pad + j() * w, pad + j() * h], [pad + w + j() * w, pad + j() * h],
                      [pad + w + j() * w, pad + h + j() * h], [pad + j() * w, pad + h + j() * h]])
    P = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(a.astype(np.float32), P, (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), P, (W, H))
    out = bg * (1 - mask[..., None]) + warped * mask[..., None]
    # lighting gradient + soft shadow
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gx, gy = rng.uniform(-1, 1), rng.uniform(-1, 1)
    light = 1 + 0.18 * (gx * (xx / W - 0.5) + gy * (yy / H - 0.5)) * 2
    out *= light[..., None]
    if rng.random() < 0.5:
        cx, cy, r = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0.2, 0.5) * max(W, H)
        sh = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))
        out *= (1 - rng.uniform(0.15, 0.35) * sh)[..., None]
    # warm / cool tint
    out *= np.array([rng.uniform(0.92, 1.05), rng.uniform(0.95, 1.02), rng.uniform(0.85, 1.0)], np.float32)
    out += nrng.normal(0, rng.uniform(2, 7), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.6:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 1.4))
    # phones often shoot at a different size; downscale
    s = rng.uniform(0.7, 1.15)
    out = cv2.resize(out, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    out = _jpeg(out, rng.randint(50, 88))
    return Image.fromarray(out), np.diag([s, s, 1.0]) @ P


def thermal(rng: random.Random, img: Image.Image):
    a = np.asarray(img.convert("L")).astype(np.float32)
    h, w = a.shape
    # fade: ink gets lighter, unevenly
    fade = cv2.resize(np.random.default_rng(rng.randint(0, 10**9)).uniform(0.35, 1.0, (8, 3)).astype(np.float32), (w, h))
    ink = 255 - a
    a = 255 - ink * fade * rng.uniform(0.6, 1.0)
    a = cv2.GaussianBlur(a, (3, 3), 0) if rng.random() < 0.5 else a
    a = np.clip(a + np.random.default_rng(rng.randint(0, 10**9)).normal(0, 4, a.shape), 0, 255).astype(np.uint8)
    img2 = Image.fromarray(cv2.cvtColor(a, cv2.COLOR_GRAY2RGB))
    if rng.random() < 0.6:
        return phone(rng, img2)
    return scan(rng, img2)


def augment(rng: random.Random, img: Image.Image, kind: str):
    r = rng.random()
    if kind == "receipt":
        f = thermal if r < 0.45 else phone if r < 0.75 else scan if r < 0.92 else clean
    else:
        f = phone if r < 0.4 else scan if r < 0.8 else clean
    out, M = f(rng, img)
    return out, M, f.__name__
