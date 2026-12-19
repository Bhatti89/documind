"""End-to-end score from the images (clean-up -> OCR engine -> model -> checks) on held-out sets.

  ../.venv/bin/python evalimg.py doctr|tesseract [limit]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

import extract
import ocr
import train
from model import Extractor

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    engine = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = Extractor().to(dev)
    m.load_state_dict(torch.load(train.MODELS / "extractor.pt", map_location=dev))
    m.eval()
    for name, folder in (("synth_test.jsonl", "synth_test"), ("sroie_test.jsonl", "sroie_test")):
        docs = train.load(name, limit)
        per, docok = defaultdict(list), 0
        for d in docs:
            key = d["id"].split("-")[-1] if d["src"] == "sroie" else d["id"].replace("ocr", "ocr")
            p = ROOT / "data" / "img" / folder / (f"{key}.jpg" if d["src"] == "sroie" else f"{d['id']}.jpg")
            im = Image.open(p).convert("RGB")
            page = im if d["src"] == "sroie" else ocr.prepare(im)[0]
            ws = ocr.read_words_doctr(page) if engine == "doctr" else ocr.read_words(page, psm=6 if d["src"] == "sroie" else None)
            words = [{"t": w["text"], "b": [float(x) for x in w["box"]]} for w in ws]
            if not words:
                rec = {"fields": {}, "doc_type": "?"}
            else:
                ids, pr, dt, dp = train.predict(m, words, page.size[0], page.size[1], dev)
                rec = extract.build_record(words, ids, pr, dt, dp)
            docok += rec["doc_type"] == d["doc_type"]
            for k, tv in train.gt_of(d).items():
                r = train.same(k, rec["fields"].get(k, {}).get("value"), tv)
                if r is not None:
                    per[k].append(r)
        allv = [x for v in per.values() for x in v]
        print(engine, name, len(docs), "field_acc", round(100 * sum(allv) / len(allv), 2),
              json.dumps({k: round(100 * sum(v) / len(v), 1) for k, v in per.items()}), "doc", round(100 * docok / len(docs), 1), flush=True)
