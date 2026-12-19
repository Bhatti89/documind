"""DocuMind field extractor: a small layout-aware transformer (LayoutLM-style, from scratch).

Each OCR word becomes one token built from
  * hashed character n-grams of its text (robust to OCR typos, no vocabulary),
  * hand features (looks like a date / amount / NTN, digits, case, ...),
  * its 2-D position on the page (bucketed x/y embeddings) and reading order.
A transformer encoder lets every word look at every other word, then
  * a token head predicts BIO field tags (VENDOR, TOTAL, DATE, ...),
  * a document head predicts the document type (invoice / receipt / bill).
"""
from __future__ import annotations

import re
import zlib

import numpy as np
import torch
import torch.nn as nn

from synth import DOC_TYPES, FIELDS

TAGS = ["O"] + [f"{p}-{f}" for f in FIELDS for p in ("B", "I")]
TAG2ID = {t: i for i, t in enumerate(TAGS)}
NB = 1 << 16  # hash buckets
MAXLEN = 512
NGRAMS = 12  # max hashed pieces per word
POSB = 64  # position buckets

RE_DATE = re.compile(r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{2,4}$|^\d{1,2}[-/ ]?(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", re.I)
RE_MON = re.compile(r"^(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[,.]?$", re.I)
RE_AMT = re.compile(r"^(rs\.?|pkr|rm|\$)?[\d,]+(\.\d{1,2})?(/-)?$", re.I)
RE_NTN = re.compile(r"^\d{7}-\d$")
RE_YEAR = re.compile(r"^(19|20)\d{2}[,.]?$")
KEYWORDS = ["total", "invoice", "date", "ntn", "gst", "tax", "sub", "due", "bill", "amount", "qty", "rate",
            "price", "cash", "change", "discount", "net", "payable", "balance", "customer", "to", "no", "#"]


def _h(s: str) -> int:
    return zlib.crc32(s.encode("utf-8", "ignore")) % (NB - 1) + 1


def shape(t: str) -> str:
    s = re.sub(r"[A-Z]", "X", t)
    s = re.sub(r"[a-z]", "x", s)
    s = re.sub(r"\d", "d", s)
    return re.sub(r"(.)\1{2,}", r"\1\1", s)


def pieces(t: str) -> list[int]:
    low = t.lower()
    out = [_h("w:" + low), _h("s:" + shape(t))]
    p = f"<{low}>"
    grams = [p[i:i + 3] for i in range(len(p) - 2)]
    if len(grams) > NGRAMS - 2:
        step = len(grams) / (NGRAMS - 2)
        grams = [grams[int(i * step)] for i in range(NGRAMS - 2)]
    out += [_h("g:" + g) for g in grams]
    return out[:NGRAMS]


NFEAT = 22


def assign_lines(words: list[dict]) -> None:
    """Words are in reading order; give each a visual line id ('vl')."""
    li, prev = 0, None
    for wd in words:
        if prev is not None:
            ph = prev["b"][3] - prev["b"][1]
            pcy, cy = (prev["b"][1] + prev["b"][3]) / 2, (wd["b"][1] + wd["b"][3]) / 2
            if wd["b"][0] < prev["b"][0] or abs(cy - pcy) > max(6, 0.6 * ph):
                li += 1
        wd["vl"] = li
        prev = wd


def featurize(words: list[dict], w: float, h: float):
    """words: [{'t','b'}] in reading order -> dict of numpy arrays."""
    n = len(words)
    ids = np.zeros((n, NGRAMS), np.int64)
    feats = np.zeros((n, NFEAT), np.float32)
    pos = np.zeros((n, 3), np.int64)
    hs = [max(1.0, wd["b"][3] - wd["b"][1]) for wd in words] or [1.0]
    medh = float(np.median(hs))
    lines = {}
    for i, wd in enumerate(words):
        lines.setdefault(wd.get("vl", -1), []).append(i)
    for i, wd in enumerate(words):
        t = wd["t"]
        p = pieces(t)
        ids[i, :len(p)] = p
        x0, y0, x1, y1 = wd["b"]
        nd = sum(ch.isdigit() for ch in t)
        nl = sum(ch.isalpha() for ch in t)
        ln = lines.get(wd.get("vl", -1), [i])
        k = ln.index(i) if i in ln else 0
        low = t.lower().strip(":#.")
        feats[i] = [
            x0 / w, y0 / h, x1 / w, y1 / h, (x1 - x0) / w, (y1 - y0) / medh,
            nd / max(1, len(t)), nl / max(1, len(t)), min(len(t), 30) / 30,
            t.isupper(), t[:1].isupper(), "," in t, "." in t, ("-" in t) or ("/" in t), t.endswith(":"),
            bool(RE_DATE.search(t)) or bool(RE_MON.match(t)), bool(RE_AMT.match(t)) and nd > 0, bool(RE_NTN.match(t)),
            bool(RE_YEAR.match(t)), k == 0, k == len(ln) - 1, low in KEYWORDS,
        ]
        b = lambda v: max(0, min(POSB - 1, int(POSB * v)))
        pos[i] = [b(x0 / w), b(x1 / w), b((y0 + y1) / 2 / h)]
    return {"ids": ids, "feats": feats, "pos": pos}


class Extractor(nn.Module):
    def __init__(self, d=256, layers=4, heads=8, ff=768, drop=0.1):
        super().__init__()
        self.emb = nn.EmbeddingBag(NB, 160, mode="mean", padding_idx=0)
        self.feat = nn.Linear(NFEAT, 64)
        self.inp = nn.Linear(160 + 64, d)
        self.px0 = nn.Embedding(POSB, d)
        self.px1 = nn.Embedding(POSB, d)
        self.py = nn.Embedding(POSB, d)
        self.order = nn.Embedding(MAXLEN, d)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)
        layer = nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.tok = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, len(TAGS)))
        self.doc = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, len(DOC_TYPES)))

    def forward(self, ids, feats, pos, mask):
        B, L, G = ids.shape
        e = self.emb(ids.view(B * L, G)).view(B, L, -1)
        x = self.inp(torch.cat([e, torch.relu(self.feat(feats))], -1))
        order = torch.arange(L, device=ids.device).clamp(max=MAXLEN - 1)
        x = x + self.px0(pos[..., 0]) + self.px1(pos[..., 1]) + self.py(pos[..., 2]) + self.order(order)[None]
        x = self.drop(self.norm(x))
        x = self.enc(x, src_key_padding_mask=~mask)
        tok = self.tok(x)
        m = mask.unsqueeze(-1).float()
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1)
        return tok, self.doc(pooled)


def collate(batch, device="cpu"):
    L = min(MAXLEN, max(len(b["ids"]) for b in batch))
    B = len(batch)
    ids = np.zeros((B, L, NGRAMS), np.int64)
    feats = np.zeros((B, L, NFEAT), np.float32)
    pos = np.zeros((B, L, 3), np.int64)
    mask = np.zeros((B, L), bool)
    tags = np.full((B, L), -100, np.int64)
    allow = np.zeros((B, L, len(TAGS)), bool)
    doc = np.zeros(B, np.int64)
    for i, b in enumerate(batch):
        n = min(L, len(b["ids"]))
        ids[i, :n] = b["ids"][:n]
        feats[i, :n] = b["feats"][:n]
        pos[i, :n] = b["pos"][:n]
        mask[i, :n] = True
        if "tags" in b:
            tags[i, :n] = b["tags"][:n]
            allow[i, :n] = b["allow"][:n]
            doc[i] = b["doc"]
    t = lambda a: torch.from_numpy(a).to(device)
    return {"ids": t(ids), "feats": t(feats), "pos": t(pos), "mask": t(mask), "tags": t(tags),
            "allow": t(allow), "doc": t(doc)}


def windows(n, size=MAXLEN, stride=384):
    """Split a long document into overlapping windows of word indices."""
    if n <= size:
        return [(0, n)]
    out, s = [], 0
    while True:
        out.append((s, min(n, s + size)))
        if s + size >= n:
            return out
        s += stride
