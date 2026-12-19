"""Train the DocuMind extractor on the GPU and evaluate it honestly.

Train:  synthetic ground-truth docs + synthetic OCR'd docs + SROIE train (real receipts)
Test:   synth_test (600 unseen synthetic docs, OCR'd from augmented images)
        sroie_test (361 real scanned receipts, never seen in training)

SROIE only labels 4 fields (company, address, date, total). For its other
words we don't know the true tag, so the loss lets them be "O or any field
SROIE doesn't annotate" (partial-label loss) instead of forcing O.

CPU use is capped to 1 thread (server rule); the heavy lifting is on the GPU.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import torch
import torch.nn.functional as Fn

torch.set_num_threads(1)

import extract
from model import (MAXLEN, TAG2ID, TAGS, Extractor, assign_lines, collate, featurize, windows)
from synth import DOC_TYPES

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("DM_DATA", ROOT / "data"))
MODELS = Path(os.environ.get("DM_MODELS", ROOT / "models"))
SROIE_FIELDS = {"VENDOR", "VENDOR_ADDR", "DATE", "TOTAL"}
SROIE_O_ALLOW = np.array([t == "O" or t.split("-", 1)[1] not in SROIE_FIELDS for t in TAGS])


def load(name, limit=None):
    out = []
    p = DATA / name
    if not p.exists():
        return out
    with open(p) as f:
        for k, line in enumerate(f):
            if limit and k >= limit:
                break
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # file still being written
                break
    return out


def to_examples(docs, train=True):
    ex = []
    for d in docs:
        ws = d["words"]
        if not ws:
            continue
        assign_lines(ws)
        F = featurize(ws, d["w"], d["h"])
        tags = np.array([TAG2ID.get(w["l"], 0) for w in ws])
        allow = np.zeros((len(ws), len(TAGS)), bool)
        allow[np.arange(len(ws)), tags] = True
        if d["src"] == "sroie":
            o = tags == 0
            ok_o = SROIE_O_ALLOW.copy()
            have = {w["l"][2:] for w in ws if w["l"] != "O"}
            for f in SROIE_FIELDS - have:  # labelling couldn't find it: it may be any O word
                ok_o[[i for i, t in enumerate(TAGS) if t != "O" and t[2:] == f]] = True
            allow[o] = ok_o
        doc = DOC_TYPES.index(d["doc_type"])
        for a, b in windows(len(ws)) if train else [(0, len(ws))]:
            ex.append({"ids": F["ids"][a:b], "feats": F["feats"][a:b], "pos": F["pos"][a:b],
                       "tags": tags[a:b], "allow": allow[a:b], "doc": doc, "src": d["src"]})
    return ex


def loss_fn(tok, doc_logits, batch):
    mask = batch["mask"]
    lp = Fn.log_softmax(tok.float(), -1)
    allowed = lp.masked_fill(~batch["allow"], -1e4)
    tok_loss = -(torch.logsumexp(allowed, -1))[mask].mean()
    return tok_loss + 0.2 * Fn.cross_entropy(doc_logits.float(), batch["doc"])


@torch.no_grad()
def predict(model, words, w, h, device):
    """words in reading order -> (tag ids, max probs, doc type, doc prob)."""
    assign_lines(words)
    F = featurize(words, w, h)
    n = len(words)
    probs = np.zeros((n, len(TAGS)), np.float32)
    cnt = np.zeros(n, np.float32)
    dprobs = np.zeros(len(DOC_TYPES), np.float32)
    for a, b in windows(n):
        batch = collate([{k: F[k][a:b] for k in F}], device)
        tok, dl = model(batch["ids"], batch["feats"], batch["pos"], batch["mask"])
        probs[a:b] += torch.softmax(tok[0].float(), -1).cpu().numpy()
        cnt[a:b] += 1
        dprobs += torch.softmax(dl[0].float(), -1).cpu().numpy()
    probs /= np.maximum(cnt, 1)[:, None]
    dprobs /= dprobs.sum()
    ids = probs.argmax(1)
    # BIO repair: an I- tag without a matching tag before it becomes B-
    for i in range(n):
        t = TAGS[ids[i]]
        if t.startswith("I-"):
            prev = TAGS[ids[i - 1]] if i else "O"
            if prev == "O" or prev[2:] != t[2:]:
                ids[i] = TAG2ID["B-" + t[2:]]
    return ids, probs.max(1), DOC_TYPES[int(dprobs.argmax())], float(dprobs.max())


# --------------------------------------------------------------------------- field scoring
def norm_text(s):
    return "".join(ch for ch in (s or "").upper() if ch.isalnum())


def same(field, pred, true):
    if true in (None, "", []):
        return None  # not scored
    if field in ("tax", "subtotal", "discount") and isinstance(true, (int, float)) and true == 0:
        return pred in (None, "", 0, 0.0)
    if pred in (None, ""):
        return False
    if field in ("date", "due_date"):
        return extract.parse_date(str(pred)) == (extract.parse_date(str(true)) or str(true))
    if field in ("total", "subtotal", "tax"):
        t = true if isinstance(true, (int, float)) else extract.parse_amount(str(true))
        return t is not None and abs(float(pred) - float(t)) < 0.011
    if field == "vendor":
        import keyvals
        a, b = keyvals.issuer_of(str(pred)), keyvals.issuer_of(str(true))
        if a and a == b:  # "K-ELECTRIC LIMITED" and "K-Electric" are the same company
            return True
    return norm_text(str(pred)) == norm_text(str(true))


def gt_of(d):
    g = d["gt"]
    if d["src"] == "sroie":
        return {"vendor": g.get("company"), "vendor_addr": g.get("address"), "date": g.get("date"), "total": g.get("total")}
    printed = set(d.get("printed") or [])
    out = {}
    for k in ("vendor", "vendor_ntn", "vendor_addr", "inv_no", "date", "due_date", "customer", "subtotal", "tax", "total"):
        lab = {v: k2 for k2, v in extract.FIELD_NAMES.items()}[k]
        if printed and lab not in printed and not (k == "tax" and g.get(k) == 0):
            continue  # not on the page, can't be read
        out[k] = g.get(k)
    # amounts printed without paise (e.g. "46,091/-") can only be read as whole rupees
    for k, lab in (("total", "TOTAL"), ("subtotal", "SUBTOTAL"), ("tax", "TAX")):
        txt = " ".join(w["t"] for w in d["words"] if w["l"][2:] == lab)
        if isinstance(out.get(k), (int, float)) and txt and not re.search(r"[.,]\d{2}(?!\d)", txt):
            out[k] = float(round(out[k]))
    return out


def evaluate(model, docs, device, with_rules=True):
    fields = {}
    doc_ok = 0
    all_ok = 0
    rule_fields = {}
    item_ok = item_n = 0
    for d in docs:
        ws = [dict(w) for w in d["words"]]
        if not ws:
            continue
        ids, pr, dt, dp = predict(model, ws, d["w"], d["h"], device)
        rec = extract.build_record(ws, ids, pr, dt, dp)
        doc_ok += dt == d["doc_type"]
        g = gt_of(d)
        ok_all = True
        for k, tv in g.items():
            pv = rec["fields"].get(k, {}).get("value")
            r = same(k, pv, tv)
            if r is None:
                continue
            fields.setdefault(k, []).append(r)
            ok_all &= r
        all_ok += ok_all
        if with_rules:
            rr = extract.rules([dict(w) for w in d["words"]])
            for k, tv in g.items():
                r = same(k, rr.get(k), tv)
                if r is not None:
                    rule_fields.setdefault(k, []).append(r)
        if d["src"] != "sroie" and d["gt"].get("items"):
            gi = d["gt"]["items"]
            pa = sorted(round(i["amount"] or 0, 2) for i in rec["items"])
            ga = sorted(round(i["amount"], 2) for i in gi)
            item_n += 1
            item_ok += pa == ga
    n = len(docs)
    res = {"docs": n, "fields": {k: round(100 * sum(v) / len(v), 2) for k, v in fields.items()},
           "field_counts": {k: len(v) for k, v in fields.items()},
           "doc_type_acc": round(100 * doc_ok / max(1, n), 2),
           "all_fields_right": round(100 * all_ok / max(1, n), 2)}
    allv = [x for v in fields.values() for x in v]
    res["field_acc"] = round(100 * sum(allv) / max(1, len(allv)), 2)
    if item_n:
        res["items_exact"] = round(100 * item_ok / item_n, 2)
    if with_rules:
        res["rules_fields"] = {k: round(100 * sum(v) / len(v), 2) for k, v in rule_fields.items()}
        allr = [x for v in rule_fields.values() for x in v]
        res["rules_field_acc"] = round(100 * sum(allr) / max(1, len(allr)), 2)
    return res


def main():
    seed = 13
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    gt = load("synth_gt.jsonl")
    oc = load("synth_ocr.jsonl")
    sr = load("sroie_train.jsonl")
    random.shuffle(oc)
    nval = max(50, len(oc) // 20)
    val_docs, oc = oc[:nval], oc[nval:]
    print(f"docs: gt {len(gt)} ocr {len(oc)} sroie {len(sr)} val {len(val_docs)}", flush=True)
    train = to_examples(gt) + to_examples(oc) * 2 + to_examples(sr) * 4
    print(f"examples {len(train)}  featurised in {time.time() - t0:.0f}s", flush=True)

    model = Extractor().to(device)
    print("params", sum(p.numel() for p in model.parameters()) // 1000, "k", flush=True)
    epochs, bs = int(os.environ.get("EPOCHS", 12)), 32
    steps = epochs * math.ceil(len(train) / bs)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-4, total_steps=steps, pct_start=0.06)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    best, hist = -1, []
    for ep in range(epochs):
        model.train()
        random.shuffle(train)
        tl, nb = 0.0, 0
        for i in range(0, len(train), bs):
            batch = collate(train[i:i + bs], device)
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                tok, dl = model(batch["ids"], batch["feats"], batch["pos"], batch["mask"])
            loss = loss_fn(tok, dl, batch)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item(); nb += 1
        model.eval()
        v = evaluate(model, val_docs, device, with_rules=False)
        hist.append({"epoch": ep + 1, "loss": round(tl / nb, 4), "val_field_acc": v["field_acc"]})
        print(f"epoch {ep + 1}/{epochs} loss {tl / nb:.4f} val field acc {v['field_acc']}% "
              f"({time.time() - t0:.0f}s)", flush=True)
        if v["field_acc"] > best:
            best = v["field_acc"]
            MODELS.mkdir(exist_ok=True)
            torch.save(model.state_dict(), MODELS / "extractor.pt")

    model.load_state_dict(torch.load(MODELS / "extractor.pt", map_location=device))
    model.eval()
    metrics = {"trained_at": time.strftime("%Y-%m-%d %H:%M"), "device": device,
               "params": sum(p.numel() for p in model.parameters()),
               "train_docs": {"synthetic_clean": len(gt), "synthetic_ocr": len(oc), "sroie_real": len(sr)},
               "history": hist}
    for name in ("synth_test.jsonl", "sroie_test.jsonl"):
        docs = load(name)
        if docs:
            metrics[name.split(".")[0]] = evaluate(model, docs, device)
            print(name, json.dumps(metrics[name.split(".")[0]]), flush=True)
    json.dump(metrics, open(MODELS / "metrics.json", "w"), indent=1)
    print("TRAIN-DONE", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
