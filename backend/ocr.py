"""Image clean-up + Tesseract OCR.

`prepare(img)` finds the page in a phone photo, flattens it (perspective),
straightens small skews and normalises size. It returns the clean page and the
3x3 matrix that maps input pixels to clean-page pixels, so ground-truth boxes
can follow the same transform during training.

`read_words(page)` runs Tesseract (1 thread) and returns words in reading order.
"""
from __future__ import annotations

import io
import os
import threading

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import cv2
import numpy as np
import pytesseract
from PIL import Image

TARGET_W = 1240  # invoices are rendered at ~150 dpi A4 width


def load_pages(data: bytes, max_pages=3) -> list[Image.Image]:
    """Bytes of an image or a PDF -> list of RGB page images."""
    if data[:4] == b"%PDF":
        import pymupdf
        doc = pymupdf.open(stream=data, filetype="pdf")
        pages = []
        for i, p in enumerate(doc):
            if i >= max_pages:
                break
            zoom = 150 / 72
            pix = p.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            pages.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
        return pages
    im = Image.open(io.BytesIO(data))
    try:  # respect phone EXIF rotation
        from PIL import ImageOps
        im = ImageOps.exif_transpose(im)
    except Exception:
        pass
    return [im.convert("RGB")]


def _order(pts):
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)


def _quad_ok(q, sw, sh):
    """Plausible paper outline: big enough, convex, corners roughly square."""
    if q is None:
        return False
    area = cv2.contourArea(q.astype(np.float32))
    if area < 0.15 * sw * sh or area > 0.985 * sw * sh:
        return False
    if not cv2.isContourConvex(q.astype(np.float32).reshape(-1, 1, 2)):
        return False
    for i in range(4):
        a, b, c = q[i - 1], q[i], q[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cos = abs(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6))
        if cos > 0.45:  # corner angle outside ~63..117 degrees
            return False
    return True


def _contrast(lab, q, bg):
    """Colour difference between the paper (inside q) and the photo border."""
    m = np.zeros(lab.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, q.astype(np.int32), 1)
    inner = cv2.erode(m, np.ones((15, 15), np.uint8))
    if inner.sum() < 100:
        return 0.0
    paper = np.median(lab[inner.astype(bool)], 0)
    return float(np.linalg.norm(paper - bg))


def _paperlike(lab, q, bg):
    """Paper is light and nearly colourless, and not darker than what surrounds it. A coloured
    banner or dark table printed *inside* a flat page fails this, so it is never cut out as the page."""
    m = np.zeros(lab.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, q.astype(np.int32), 1)
    inner = cv2.erode(m, np.ones((15, 15), np.uint8)).astype(bool)
    if inner.sum() < 100:
        return False
    L, a, b = np.median(lab[inner], 0)
    chroma = float(np.hypot(a - 128, b - 128))
    return L > 140 and chroma < 30 and L > bg[0] - 8


def _poly4(c):
    peri = cv2.arcLength(c, True)
    for eps in (0.015, 0.02, 0.03, 0.05, 0.08):
        approx = cv2.approxPolyDP(c, eps * peri, True)
        if len(approx) == 4:
            return _order(approx)
    return None


def find_page(rgb_or_gray: np.ndarray):
    """Return 4 corners of the paper if the photo shows a page on a background."""
    a = rgb_or_gray if rgb_or_gray.ndim == 3 else cv2.cvtColor(rgb_or_gray, cv2.COLOR_GRAY2RGB)
    h, w = a.shape[:2]
    scale = min(1.0, 800 / max(h, w))
    small = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else a.copy()
    sh, sw = small.shape[:2]
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    cands = []
    # 1) distance from the border colour (background) -> paper mask
    border = np.concatenate([lab[:6].reshape(-1, 3), lab[-6:].reshape(-1, 3),
                             lab[:, :6].reshape(-1, 3), lab[:, -6:].reshape(-1, 3)])
    bg = np.median(border, 0)
    dist = np.linalg.norm(lab - bg, axis=2)
    dist = cv2.GaussianBlur(dist, (7, 7), 0)
    if np.percentile(dist, 90) > 12:
        _, m = cv2.threshold(np.clip(dist * 4, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cands.append(_poly4(cv2.convexHull(max(cnts, key=cv2.contourArea))))
    # 2) edges
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    ed = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 90)
    ed = cv2.dilate(ed, np.ones((3, 3), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(ed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
        cands.append(_poly4(cv2.convexHull(c)))
    good = [q for q in cands if _quad_ok(q, sw, sh) and _contrast(lab, q, bg) > 22 and _paperlike(lab, q, bg)]
    if not good:
        return None
    best = max(good, key=lambda q: cv2.contourArea(q.astype(np.float32)))
    return best / scale


def deskew_angle(gray: np.ndarray) -> float:
    """Small rotation (degrees) that makes text lines horizontal.

    Projection-profile search: the right angle gives the sharpest
    row-sum profile (text lines and gaps line up)."""
    h, w = gray.shape
    s = 700 / max(h, w)
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if bw.mean() < 2:
        return 0.0
    sh, sw = bw.shape
    # keep only character-sized blobs (drop colour bands, table rules, logos)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    keep = np.zeros(n, bool)
    hh, ww = st[:, cv2.CC_STAT_HEIGHT], st[:, cv2.CC_STAT_WIDTH]
    keep[(hh >= 2) & (hh <= max(6, 0.04 * sh)) & (ww <= 0.08 * sw)] = True
    keep[0] = False
    if keep.sum() < 20:
        return 0.0
    bw = (keep[lab] * 255).astype(np.uint8)
    # 1) text-line blobs: join letters horizontally, fit each long line
    lines = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1)))
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
    angs, wts = [], []
    for i in range(1, n2):
        x, y, w_, h_, a_ = st2[i]
        if w_ < 60 or w_ < 4 * h_:
            continue
        ys, xs = np.nonzero(lab2[y:y + h_, x:x + w_] == i)
        if len(xs) < 50:
            continue
        k = np.polyfit(xs.astype(np.float64), ys.astype(np.float64), 1)[0]
        a = np.degrees(np.arctan(k))
        if abs(a) < 7:
            angs.append(a)
            wts.append(w_)
    if len(angs) >= 4:
        o = np.argsort(angs)
        cw = np.cumsum(np.array(wts, float)[o])
        med = float(np.array(angs)[o][np.searchsorted(cw, cw[-1] / 2)])
        return round(med, 2) if abs(med) >= 0.2 else 0.0
    # 2) fallback: projection profile
    c = (sw / 2, sh / 2)

    def score(a):
        R = cv2.getRotationMatrix2D(c, a, 1.0)
        r = cv2.warpAffine(bw, R, (sw, sh), flags=cv2.INTER_NEAREST)
        prof = r.sum(1, dtype=np.float64)
        return float(np.sum(prof ** 2))

    angs = np.arange(-6, 6.01, 0.5)
    sc = [score(a) for a in angs]
    best = angs[int(np.argmax(sc))]
    fine = np.arange(best - 0.5, best + 0.51, 0.1)
    sc2 = [score(a) for a in fine]
    best = float(fine[int(np.argmax(sc2))])
    return best if abs(best) >= 0.2 else 0.0


def prepare(img: Image.Image):
    """-> (clean RGB page, 3x3 matrix input->clean, info dict)."""
    rgb = np.asarray(img.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    M = np.eye(3)
    info = {"flattened": False, "rotated": 0.0, "scaled": 1.0}
    quad = find_page(rgb)
    if quad is not None:
        tl, tr, br, bl = quad
        wid = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
        hei = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
        if wid > 200 and hei > 200:
            dst = np.array([[0, 0], [wid - 1, 0], [wid - 1, hei - 1], [0, hei - 1]], np.float32)
            P = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
            rgb = cv2.warpPerspective(rgb, P, (int(wid), int(hei)), flags=cv2.INTER_CUBIC,
                                      borderMode=cv2.BORDER_REPLICATE)
            M = P @ M
            info["flattened"] = True
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ang = deskew_angle(gray)
    if abs(ang) > 0.3:
        h, w = gray.shape
        R = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        rgb = cv2.warpAffine(rgb, R, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        M = np.vstack([R, [0, 0, 1]]) @ M
        info["rotated"] = round(ang, 2)
    h, w = rgb.shape[:2]
    # receipts are narrow: keep their aspect, just make text big enough
    target = TARGET_W if w > h * 0.55 else 640
    s = target / w
    if abs(s - 1) > 0.05:
        rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        M = np.diag([s, s, 1.0]) @ M
        info["scaled"] = round(s, 3)
    return Image.fromarray(rgb), M, info


def binarize_for_ocr(page: Image.Image) -> Image.Image:
    g = cv2.cvtColor(np.asarray(page), cv2.COLOR_RGB2GRAY)
    # even out shadows / uneven light
    bg = cv2.medianBlur(cv2.dilate(g, np.ones((7, 7), np.uint8)), 31)
    norm = cv2.divide(g, bg, scale=255)
    # erase long ruling lines (table grids, boxes): Tesseract skips text inside boxes
    h, w = norm.shape
    _, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    hl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 12), 1)))
    vl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 25))))
    lines = cv2.dilate(cv2.bitwise_or(hl, vl), np.ones((3, 3), np.uint8))
    norm = norm.copy()
    norm[lines > 0] = 255
    return Image.fromarray(norm)


def read_words(page: Image.Image, psm=None) -> list[dict]:
    w, h = page.size
    if psm is None:
        psm = 6 if w < h * 0.55 else 3  # receipts: single block of text
    im = binarize_for_ocr(page)
    d = pytesseract.image_to_data(im, lang="eng", config=f"--oem 1 --psm {psm}",
                                  output_type=pytesseract.Output.DICT)
    words = []
    for i, t in enumerate(d["text"]):
        t = (t or "").strip()
        if not t:
            continue
        conf = float(d["conf"][i])
        if conf < 0 and len(t) < 2:
            continue
        x, y, ww, hh = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        words.append({"text": t, "box": [x, y, x + ww, y + hh], "conf": max(conf, 0) / 100,
                      "line": (d["block_num"][i], d["par_num"][i], d["line_num"][i])})
    return reading_order(words)


# --------------------------------------------------------------------------- docTR (GPU) engine
ENGINE = os.environ.get("DM_OCR", "doctr")
_doctr = None
_doctr_lock = threading.Lock()  # one page at a time on the shared GPU


def _doctr_model():
    global _doctr
    if _doctr is None:
        import torch
        from doctr.models import ocr_predictor
        torch.set_num_threads(1)
        m = ocr_predictor(det_arch="db_resnet50", reco_arch="crnn_vgg16_bn", pretrained=True,
                          assume_straight_pages=True, preserve_aspect_ratio=True, symmetric_pad=True)
        _doctr = m.cuda().eval() if torch.cuda.is_available() else m.eval()
    return _doctr


def read_words_doctr(page: Image.Image) -> list[dict]:
    """Text detection + recognition networks (docTR) on the GPU: much better than Tesseract on
    coloured bands, white-on-dark headers, tables and phone photos."""
    import torch
    W, H = page.size
    with _doctr_lock, torch.no_grad():
        res = _doctr_model()([np.asarray(page.convert("RGB"))])
    words = []
    for bi, b in enumerate(res.pages[0].blocks):
        for li, ln in enumerate(b.lines):
            for w in ln.words:
                t = (w.value or "").strip()
                if not t:
                    continue
                (x0, y0), (x1, y1) = w.geometry
                words.append({"text": t, "box": [x0 * W, y0 * H, x1 * W, y1 * H], "conf": float(w.confidence),
                              "line": (bi, 0, li)})
    return reading_order(words)


def read(page: Image.Image) -> list[dict]:
    """The production OCR: docTR when available, Tesseract otherwise (or if DM_OCR=tesseract)."""
    if ENGINE == "doctr":
        try:
            return read_words_doctr(page)
        except Exception as e:  # no GPU / model download failed: fall back, never fail the upload
            print("docTR unavailable, using Tesseract:", e, flush=True)
    return read_words(page)


def reading_order(words: list[dict]) -> list[dict]:
    """Group words into visual lines (by y overlap), sort lines top-down, words left-right."""
    if not words:
        return words
    ws = sorted(words, key=lambda w: (w["box"][1] + w["box"][3]) / 2)
    lines, cur = [], [ws[0]]
    for w in ws[1:]:
        cy = (w["box"][1] + w["box"][3]) / 2
        ref = cur[-1]
        rh = ref["box"][3] - ref["box"][1]
        rcy = sum((c["box"][1] + c["box"][3]) / 2 for c in cur) / len(cur)
        if abs(cy - rcy) <= max(6, 0.55 * rh):
            cur.append(w)
        else:
            lines.append(cur)
            cur = [w]
    lines.append(cur)
    out = []
    for li, ln in enumerate(lines):
        for w in sorted(ln, key=lambda w: w["box"][0]):
            w["vline"] = li
            out.append(w)
    return out


def transform_box(box, M):
    x0, y0, x1, y1 = box
    pts = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], float).T
    q = M @ pts
    q = q[:2] / q[2]
    return [float(q[0].min()), float(q[1].min()), float(q[0].max()), float(q[1].max())]
