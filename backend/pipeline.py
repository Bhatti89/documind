"""Production pipeline: file bytes -> clean page -> OCR -> model -> checked record.

Runs on CPU with one thread (the server is shared); a page takes about a second.
"""
from __future__ import annotations

import hashlib
import io
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch

torch.set_num_threads(1)

import extract
import ocr
from model import TAGS, Extractor
from synth import ITEMS, SUFFIX
from train import predict

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(os.environ.get("DM_MODELS", ROOT / "models"))

_lock = threading.Lock()
_model = None


def model():
    global _model
    with _lock:
        if _model is None:
            m = Extractor()
            m.load_state_dict(torch.load(MODELS / "extractor.pt", map_location="cpu"))
            m.eval()
            _model = m
    return _model


# --------------------------------------------------------------------------- spend category
CATEGORIES = list(SUFFIX) + ["Groceries", "Utilities"]
_cat = None


def categoriser():
    """Tiny TF-IDF + logistic regression over vendor name + item text (trained on start-up)."""
    global _cat
    if _cat is None:
        import random
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from synth import PREFIX, SHOP_ITEMS, SHOP_TYPES, UTILITIES
        rng = random.Random(0)
        X, y = [], []
        for cat, sufs in SUFFIX.items():
            for _ in range(300):
                its = rng.sample(ITEMS.get(cat, ITEMS["Office supplies"]), min(3, len(ITEMS.get(cat, []))))
                txt = f"{rng.choice(PREFIX)} {rng.choice(sufs)} " + " ".join(i[0] for i in its[:rng.randint(0, 3)])
                X.append(txt); y.append(cat)
        for _ in range(300):
            X.append(f"{rng.choice(PREFIX)} {rng.choice(SHOP_TYPES)} " + " ".join(i[0] for i in rng.sample(SHOP_ITEMS, rng.randint(0, 3))))
            y.append("Groceries")
        for _ in range(200):
            X.append(rng.choice(UTILITIES)[0] + " " + rng.choice(["electricity", "gas", "units consumed", "broadband", ""]))
            y.append("Utilities")
        _cat = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True),
                             LogisticRegression(max_iter=600, C=4.0))
        _cat.fit(X, y)
    return _cat


def categorise(rec):
    v = rec["fields"].get("vendor", {}).get("value", "")
    txt = v + " " + " ".join(i["desc"] for i in rec["items"][:6])
    if rec["doc_type"] == "bill":
        txt += " units consumed"
    p = categoriser().predict_proba([txt])[0]
    k = int(p.argmax())
    return categoriser().classes_[k], float(p[k])


# --------------------------------------------------------------------------- main entry
def process_page(page_img, original=None):
    t = {}
    t0 = time.time()
    page, M, info = ocr.prepare(page_img)
    t["clean"] = time.time() - t0
    t1 = time.time()
    words = [{"t": w["text"], "b": [float(x) for x in w["box"]], "c": w["conf"]} for w in ocr.read(page)]
    t["ocr"] = time.time() - t1
    t2 = time.time()
    if not words:
        rec = {"doc_type": "unknown", "doc_type_conf": 0.0, "fields": {}, "items": [], "checks": [], "repairs": []}
        ids, pr = [], []
    else:
        ids, pr, dt, dp = predict(model(), words, page.size[0], page.size[1], "cpu")
        rec = extract.build_record(words, ids, pr, dt, dp)
    t["model"] = time.time() - t2
    if words:
        rec["category"], rec["category_conf"] = categorise(rec)
    rec["confidence"] = overall_conf(rec)
    rec["status"] = status(rec)
    rec["timing_ms"] = {k: round(v * 1000) for k, v in t.items()}
    rec["prep"] = info
    tagged = [{"t": w["t"], "b": [round(x, 1) for x in w["b"]], "tag": TAGS[int(ids[i])],
               "p": round(float(pr[i]), 3)} for i, w in enumerate(words)]
    return page, rec, tagged


def warm_up():
    """Load the OCR networks and the extractor once at start-up so the first visitor doesn't wait."""
    try:
        from PIL import Image
        model()
        ocr.read(Image.new("RGB", (400, 200), "white"))
    except Exception as e:  # warming is best effort
        print("warm-up skipped:", e, flush=True)


def overall_conf(rec):
    key = [rec["fields"][k]["conf"] for k in ("vendor", "date", "total") if k in rec["fields"]]
    missing = 3 - len(key)
    c = (sum(key) / len(key) if key else 0) * (0.75 ** missing)
    bad = sum(1 for ch in rec["checks"] if not ch["ok"])
    return round(c * (0.8 ** bad), 3)


def status(rec):
    bad = [c for c in rec["checks"] if not c["ok"]]
    tot = rec["fields"].get("total")
    if not tot or not rec["fields"].get("vendor"):
        return "review"
    if tot.get("computed") or tot["conf"] < 0.6:
        return "review"  # a total we worked out, or barely read, needs a human glance
    if bad or rec["confidence"] < 0.8:
        return "review"
    return "auto"


def process_bytes(data: bytes):
    pages = ocr.load_pages(data)
    page, rec, tagged = process_page(pages[0])
    rec["pages"] = len(pages)
    rec["sha1"] = hashlib.sha1(data).hexdigest()
    rec["phash"] = phash(page)
    return page, rec, tagged


def phash(img, size=16):
    """Perceptual hash: catches the same paper scanned / photographed twice."""
    g = np.asarray(img.convert("L").resize((size * 4, size * 4)), np.float32)
    import cv2
    d = cv2.dct(g)[:size, :size]
    bits = (d > np.median(d)).flatten()
    return "".join("1" if b else "0" for b in bits)


def hamming(a, b):
    return sum(x != y for x, y in zip(a, b)) if a and b else 999
