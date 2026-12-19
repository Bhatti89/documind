"""Build training / test data for the field extractor.

Two sources of synthetic examples:
  gt   - ground-truth words straight from the renderer, with light text noise
         (cheap: thousands per minute, teaches layout + language)
  ocr  - the render is augmented (scan / phone / thermal), cleaned with the
         same `ocr.prepare` used in production, read by Tesseract, and each
         OCR word inherits the label of the ground-truth word under it
         (teaches the model real OCR mistakes)

plus real receipts from ICDAR-2019 SROIE (company / date / address / total),
re-OCR'd with our Tesseract pipeline so train and test see the same OCR.

Output: data/<name>.jsonl, one document per line:
  {"id", "src", "doc_type", "w", "h", "words": [{"t", "b":[x0,y0,x1,y1], "l": "B-TOTAL"}], "gt": {...}}
"""
from __future__ import annotations

import argparse
import difflib
import io
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

import augment
import ocr
import synth

DATA = Path(os.environ.get("DM_DATA", Path(__file__).resolve().parent.parent / "data"))


def bio(words_lab_inst):
    """[(label, inst)] in reading order -> BIO tags."""
    out, prev = [], None
    for lab, inst in words_lab_inst:
        if lab == "O":
            out.append("O")
            prev = None
            continue
        key = (lab, inst)
        out.append(("I-" if key == prev else "B-") + lab)
        prev = key
    return out


def _sim(a, b):
    a, b = a.lower(), b.lower()
    if a == b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def align(ocr_words, gt_words, gt_boxes):
    """Give each OCR word the label of the ground-truth word(s) it covers."""
    res = []
    for w in ocr_words:
        b = w["box"]
        bw, bh = b[2] - b[0], b[3] - b[1]
        best, bs = None, 0.0
        for g, gb in zip(gt_words, gt_boxes):
            ix = min(b[2], gb[2]) - max(b[0], gb[0])
            iy = min(b[3], gb[3]) - max(b[1], gb[1])
            if ix <= 0 or iy <= 0:
                continue
            inter = ix * iy
            cover = inter / max(1.0, min(bw * bh, (gb[2] - gb[0]) * (gb[3] - gb[1])))
            s = cover + 0.5 * _sim(w["text"], g.text)
            if s > bs:
                best, bs = g, s
        if best is not None and bs > 0.45:
            res.append((best.label, best.inst))
        else:
            res.append(("O", -1))
    return res


def noisy(rng, t):
    """Simulate common OCR slips on clean text."""
    if rng.random() > 0.08 or len(t) < 2:
        return t
    subs = {"0": "O", "O": "0", "1": "l", "l": "1", "5": "S", "S": "5", "8": "B", ",": ".", ".": ",",
            "I": "1", "e": "c", "rn": "m", "m": "rn", "-": "~", ":": ";"}
    k = rng.choice(list(subs))
    if k in t:
        return t.replace(k, subs[k], 1)
    i = rng.randrange(len(t))
    return t[:i] + t[i + 1:] if rng.random() < 0.5 else t


def make_gt(rng, idx):
    c, gt = synth.render(rng)
    words = [{"text": noisy(rng, w.text), "box": [float(v) for v in w.box]} for w in c.words]
    # mild geometric jitter (as if OCR boxes were slightly off)
    for w in words:
        j = rng.uniform(-2, 2)
        w["box"] = [w["box"][0] + j, w["box"][1] + j, w["box"][2] + j, w["box"][3] + j]
    for w, g in zip(words, c.words):
        w["lab"], w["inst"] = g.label, g.inst
    words = ocr.reading_order(words)
    tags = bio([(w["lab"], w["inst"]) for w in words])
    return {"id": f"gt{idx}", "src": "gt", "doc_type": gt["doc_type"], "w": c.w, "h": c.h,
            "words": [{"t": w["text"], "b": [round(v, 1) for v in w["box"]], "l": t} for w, t in zip(words, tags)],
            "gt": _jsonable(gt), "printed": sorted({w.label for w in c.words} - {"O"})}


def make_ocr(rng, idx, save_img_dir=None, kind=None):
    c, gt = synth.render(rng, kind)
    img, M1, how = augment.augment(rng, c.img, gt["doc_type"])
    page, M2, info = ocr.prepare(img)
    M = M2 @ M1
    gboxes = [ocr.transform_box(w.box, M) for w in c.words]
    ows = ocr.read(page)
    labs = align(ows, c.words, gboxes)
    tags = bio(labs)
    if save_img_dir:
        img.convert("RGB").save(Path(save_img_dir) / f"ocr{idx}.jpg", quality=80)
    return {"id": f"ocr{idx}", "src": "ocr", "aug": how, "doc_type": gt["doc_type"],
            "w": page.size[0], "h": page.size[1],
            "words": [{"t": w["text"], "b": [round(float(v), 1) for v in w["box"]], "l": t} for w, t in zip(ows, tags)],
            "gt": _jsonable(gt), "printed": sorted({w.label for w in c.words} - {"O"})}


def _jsonable(gt):
    return json.loads(json.dumps(gt, default=str))


# --------------------------------------------------------------------------- SROIE
def _norm(s):
    return "".join(ch for ch in s.lower() if ch.isalnum())


def label_sroie(words, ent):
    """Find each entity's words in the OCR stream (fuzzy) and tag them."""
    labs = [("O", -1)] * len(words)
    toks = [_norm(w["text"]) for w in words]

    def best_span(target, maxlen, prefer_last=False, cond=None):
        t = _norm(target)
        if not t:
            return None
        best, bs = None, 0.0
        n = len(toks)
        for i in range(n):
            if not toks[i]:
                continue
            acc = ""
            for j in range(i, min(n, i + maxlen)):
                acc += toks[j]
                if len(acc) > len(t) * 1.4 + 3:
                    break
                r = difflib.SequenceMatcher(None, acc, t).ratio()
                if cond and not cond(i, j):
                    continue
                if r > bs + (1e-6 if not prefer_last else -1e-6):
                    best, bs = (i, j), r
        return best if bs >= 0.8 else None

    inst = 0
    for key, lab, maxlen in (("company", "VENDOR", 12), ("address", "VENDOR_ADDR", 40), ("date", "DATE", 4)):
        sp = best_span(ent.get(key) or "", maxlen)
        if sp:
            inst += 1
            for k in range(sp[0], sp[1] + 1):
                if labs[k][0] == "O":
                    labs[k] = (lab, inst)
    # total: an amount equal to the total, preferring a line that says "total"
    tot = (ent.get("total") or "").replace(",", "").strip()
    try:
        tv = float(tot.replace("RM", "").replace("$", ""))
    except ValueError:
        tv = None
    if tv is not None:
        cands = []
        for k, w in enumerate(words):
            s = w["text"].replace(",", "").replace("RM", "").replace("$", "")
            try:
                v = float(s)
            except ValueError:
                continue
            if abs(v - tv) < 0.005:
                line = [x["text"].lower() for x in words if x.get("vline") == w.get("vline")]
                txt = " ".join(line)
                score = ("total" in txt) * 3 - ("sub" in txt) * 2 - ("excl" in txt) - ("gst" in txt and "incl" not in txt) \
                        - ("cash" in txt) - ("change" in txt) - ("round" in txt) + ("incl" in txt) + ("net" in txt)
                cands.append((score, w["box"][1], k))
        if cands:
            cands.sort(key=lambda c: (c[0], -c[1]), reverse=True)
            inst += 1
            labs[cands[0][2]] = ("TOTAL", inst)
    return labs


def sroie(split, limit=None, img_dir=None):
    import pyarrow.parquet as pq
    from PIL import Image
    t = pq.read_table(DATA / "sroie" / f"{split}.parquet", columns=["image", "key", "entities"])
    rows = t.to_pylist()
    for i, r in enumerate(rows[:limit]):
        img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        page, M, info = ocr.prepare(img)
        ws = ocr.read(page) if ocr.ENGINE == "doctr" else ocr.read_words(page, psm=6)
        labs = label_sroie(ws, r["entities"] or {})
        tags = bio(labs)
        if img_dir:
            page.save(Path(img_dir) / f"{r['key']}.jpg", quality=80)
        yield {"id": f"sroie-{split}-{r['key']}", "src": "sroie", "doc_type": "receipt",
               "w": page.size[0], "h": page.size[1],
               "words": [{"t": w["text"], "b": [round(float(v), 1) for v in w["box"]], "l": tg} for w, tg in zip(ws, tags)],
               "gt": {"doc_type": "receipt", **{k: v for k, v in (r["entities"] or {}).items()}}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["gt", "ocr", "sroie"])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--imgs", default=None)
    ap.add_argument("--kind", default=None, choices=[None, "invoice", "receipt", "bill"])
    a = ap.parse_args()
    out = DATA / a.out
    if a.imgs:
        Path(a.imgs).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(out, "w") as f:
        if a.what == "sroie":
            for k, d in enumerate(sroie(a.split, None if a.n <= 0 else a.n, a.imgs)):
                f.write(json.dumps(d) + "\n")
                if k % 50 == 0:
                    print(f"sroie {a.split} {k} {time.time() - t0:.0f}s", flush=True)
        else:
            rng = random.Random(a.seed)
            for k in range(a.n):
                d = make_gt(rng, k) if a.what == "gt" else make_ocr(rng, k, a.imgs, a.kind)
                f.write(json.dumps(d) + "\n")
                if k % 100 == 0:
                    print(f"{a.what} {k}/{a.n} {time.time() - t0:.0f}s", flush=True)
    print("DONE", a.what, a.n, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
