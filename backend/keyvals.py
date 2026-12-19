"""Label -> value reading: a second opinion next to the model.

Real bills and invoices print most header fields as "Label: value" or as a
label cell with its value to the right / just below ("Due Date | 21-09-2026").
The model reads those well on layouts like its training data; on a layout it
has never seen (a PTCL bill, a KE bill) these labels are what a person reads.

cells(words)  visual lines -> cells, split at wide gaps (two-column pages
              otherwise merge into one line)
read(words)   -> {field: {"value", "raw", "idx"}} for total, date, due date,
              invoice no, NTN, sales tax
vendor(words) -> a known Pakistani company named on the page, if any
doc_type(words) -> "bill" / "receipt" / "invoice" when the wording is decisive
"""
from __future__ import annotations

import re
import statistics

import extract

# ---------------------------------------------------------------- labels (checked on lower-case cell text)
LABELS = {
    "total": [r"grand\s*total", r"total\s*amount\s*(due|payable)", r"amount\s*payable", r"net\s*payable",
              r"total\s*payable", r"payable\s*within\s*due\s*date", r"net\s*amount", r"total\s*due",
              r"balance\s*due", r"amount\s*due", r"invoice\s*total", r"net\s*total", r"total\s*\(?(pkr|rs)",
              r"total\s*incl", r"^total\b"],
    "date": [r"(issue|invoice|bill|billing|receipt|document)\s*date", r"date\s*of\s*(issue|invoice)",
             r"^dated?\b", r"^date\s*[:/]"],
    "due_date": [r"due\s*date", r"pay\s*by", r"last\s*date", r"payment\s*due"],
    "inv_no": [r"invoice\s*(#|no\b|no\.|number|num)", r"\binv\s*(#|no)", r"bill\s*(#|no\b|no\.|number)",
               r"receipt\s*(#|no\b|no\.|number)", r"reference\s*(#|no\b|no\.|number)", r"\bref\.?\s*(#|no)",
               r"sales\s*tax\s*invoice\s*(#|no)", r"fbr\s*invoice\s*(#|no)", r"^invoice\s*#?$"],
    "tax": [r"sales\s*tax(?!\s*(reg|no|#|invoice))", r"\bg\.?s\.?t\b(?!\s*(reg|no|#))", r"fed\s*/\s*sales\s*tax",
            r"\bs\.?\s*tax\b", r"\bvat\b"],
}
NOT_TOTAL = re.compile(r"sub\s*-?\s*total|after\s*due|service\s*charges|before\s*tax|excl|items?\s*total|"
                       r"total\s*(qty|quantity|items|units|discount|tax)|tax\s*total|^total\s*:\s*$")
NTN_LABEL = re.compile(r"ntn(?![a-z])|national\s*tax", re.I)
CUSTOMER_HINT = re.compile(r"customer|buyer|consumer|bill\s*to|cnic|client", re.I)
RE_NTN = re.compile(r"\b(\d{7})\s*-\s*(\d)\b")

# ---------------------------------------------------------------- known issuers (bills, telcos, big stores)
KNOWN = [
    ("Pakistan Telecommunication Company Limited (PTCL)", [r"pakistan\s*tele\s*communication", r"\bptcl\b", r"ptcl\.com\.pk"]),
    ("K-Electric", [r"k\s*-?\s*electric", r"ke\.com\.pk"]),
    ("Lahore Electric Supply Company (LESCO)", [r"\blesco\b", r"lahore\s*electric\s*supply"]),
    ("Islamabad Electric Supply Company (IESCO)", [r"\biesco\b", r"islamabad\s*electric\s*supply"]),
    ("Faisalabad Electric Supply Company (FESCO)", [r"\bfesco\b", r"faisalabad\s*electric\s*supply"]),
    ("Gujranwala Electric Power Company (GEPCO)", [r"\bgepco\b", r"gujranwala\s*electric"]),
    ("Multan Electric Power Company (MEPCO)", [r"\bmepco\b", r"multan\s*electric"]),
    ("Peshawar Electric Supply Company (PESCO)", [r"\bpesco\b", r"peshawar\s*electric"]),
    ("Hyderabad Electric Supply Company (HESCO)", [r"\bhesco\b", r"hyderabad\s*electric"]),
    ("Sukkur Electric Power Company (SEPCO)", [r"\bsepco\b", r"sukkur\s*electric"]),
    ("Quetta Electric Supply Company (QESCO)", [r"\bqesco\b", r"quetta\s*electric"]),
    ("Sui Northern Gas Pipelines Limited (SNGPL)", [r"\bsngpl\b", r"sui\s*northern"]),
    ("Sui Southern Gas Company (SSGC)", [r"\bssgc\b", r"sui\s*southern"]),
    ("Nayatel", [r"\bnayatel\b"]),
    ("StormFiber", [r"storm\s*fiber"]),
    ("Jazz", [r"\bjazz\b(?!\s*cash)"]),
    ("Zong", [r"\bzong\b"]),
    ("Telenor", [r"\btelenor\b"]),
    ("Ufone", [r"\bufone\b(?!\s*4g)"]),
    ("WASA", [r"\bwasa\b", r"water\s*(and|&)\s*sanitation\s*agency"]),
    ("Imtiaz Super Market", [r"\bimtiaz\b"]),
    ("Al-Fatah", [r"al\s*-?\s*fatah"]),
    ("Carrefour", [r"carrefour"]),
    ("Metro Cash & Carry", [r"metro\s*cash"]),
    ("Chase Up", [r"chase\s*up"]),
    ("Naheed Supermarket", [r"\bnaheed\b"]),
    ("D.Watson", [r"d\s*\.?\s*watson"]),
]
BILL_WORDS = re.compile(r"amount\s*after\s*due\s*date|payable\s*after\s*due\s*date|payable\s*within\s*due\s*date|"
                        r"billing\s*month|bill\s*month|units\s*consumed|meter\s*(no|reading)|consumer\s*(id|no|name)|"
                        r"previous\s*reading|present\s*reading|late\s*(pay|payment)\s*surcharge|account\s*id", re.I)
RECEIPT_WORDS = re.compile(r"\bcash\b|\bchange\b|thank\s*you|pos\s*(id|no)|cashier|fbr\s*invoice|tendered", re.I)
INVOICE_WORDS = re.compile(r"bill\s*to|ship\s*to|payment\s*terms|terms\s*&?\s*conditions|purchase\s*order|"
                           r"\bp\.?o\.?\s*(no|#)|bank\s*details|\biban\b", re.I)


def cells(words):
    """-> list of cells: {'text','idx','x0','x1','y0','y1','line'}"""
    if not words:
        return []
    from model import assign_lines
    if "vl" not in words[0]:
        assign_lines(words)
    hs = [w["b"][3] - w["b"][1] for w in words if w["b"][3] > w["b"][1]]
    gap = 1.8 * (statistics.median(hs) if hs else 12)
    out = []
    by_line = {}
    for i, w in enumerate(words):
        by_line.setdefault(w["vl"], []).append(i)
    for ln, idx in sorted(by_line.items()):
        idx = sorted(idx, key=lambda i: words[i]["b"][0])
        cur = []
        for i in idx:
            if words[i]["t"] in ("|", "¦"):
                if cur:
                    out.append(_cell(words, cur, ln))
                cur = []
                continue
            if cur and words[i]["b"][0] - words[cur[-1]]["b"][2] > gap:
                out.append(_cell(words, cur, ln))
                cur = []
            cur.append(i)
        if cur:
            out.append(_cell(words, cur, ln))
    return out


def _cell(words, idx, ln):
    bs = [words[i]["b"] for i in idx]
    return {"text": " ".join(words[i]["t"] for i in idx), "idx": list(idx), "line": ln,
            "x0": min(b[0] for b in bs), "x1": max(b[2] for b in bs),
            "y0": min(b[1] for b in bs), "y1": max(b[3] for b in bs)}


def _value_after_label(cell, pat):
    """'Due Date: 21-09-2026' in one cell -> '21-09-2026'"""
    m = re.search(pat, cell["text"].lower())
    if not m:
        return None
    rest = cell["text"][m.end():].strip(" :#.-|")
    rest = re.sub(r"^(no|number|#)\b[.:#]?\s*", "", rest, flags=re.I).strip(" :#.-")
    return rest or None


def _neighbours(cs, c):
    """The cell right of c on its line, then the cell just below c (overlapping columns)."""
    same = sorted([d for d in cs if d["line"] == c["line"] and d["x0"] >= c["x1"] - 2], key=lambda d: d["x0"])
    below = sorted([d for d in cs if d["y0"] > c["y1"] - 2 and d["y0"] - c["y1"] < 2.2 * (c["y1"] - c["y0"]) + 8
                    and min(d["x1"], c["x1"]) - max(d["x0"], c["x0"]) > 0], key=lambda d: d["y0"])
    return same[:2] + below[:1]


def _parse(field, s):
    if field in ("date", "due_date"):
        return extract.parse_date(s)
    if field in ("total", "tax"):
        toks = re.findall(r"(?:rs\.?\s*)?-?[\d][\d,]*(?:\.\d{1,2})?(?:/-)?", s, flags=re.I)
        vals = [extract.parse_amount(t) for t in toks]
        vals = [v for v in vals if v is not None]
        return vals[-1] if vals else None
    if field == "inv_no":
        m = re.search(r"[A-Za-z0-9][A-Za-z0-9/\-]{2,}(?:\s\d{4,})*", s)
        if not m or not re.search(r"\d", m.group(0)):
            return None
        return m.group(0)
    return s


def read(words):
    cs = cells(words)
    found = {}
    for field, pats in LABELS.items():
        best = None
        for rank, pat in enumerate(pats):
            for c in cs:
                low = c["text"].lower()
                if not re.search(pat, low):
                    continue
                if field == "total" and NOT_TOTAL.search(low):
                    continue
                if field == "date" and re.search(r"due|after|before", low):
                    continue
                if field == "tax" and re.search(r"w\.?\s*h\.?\s*tax|withholding|income\s*tax|incl", low):
                    continue
                if field == "inv_no" and CUSTOMER_HINT.search(low):
                    continue
                cands = []
                inline = _value_after_label(c, pat)
                if inline:
                    cands.append((inline, c["idx"]))
                for d in _neighbours(cs, c):
                    cands.append((d["text"], d["idx"]))
                for raw, idx in cands:
                    v = _parse(field, raw)
                    if v is None or v == "":
                        continue
                    if field in ("total", "tax") and v <= 0:
                        continue
                    key = (rank, c["y0"] if field != "total" else -c["y0"] * 0)
                    if best is None or key < best[0]:
                        best = (key, {"value": v, "raw": raw.strip(), "idx": idx, "rank": rank})
                    break
            if best:
                break
        if best:
            found[field] = best[1]
    # NTN: first 1234567-8 on a line that says NTN and is not the customer's
    for c in cs:
        txt = c["text"]
        ctx = " ".join(d["text"] for d in cs if d["line"] == c["line"] and d["x1"] <= c["x1"])
        if NTN_LABEL.search(ctx) and not CUSTOMER_HINT.search(ctx):
            m = RE_NTN.search(txt.translate(extract.DIGIT_FIX)) if re.search(r"\d", txt) else None
            if m:
                found["vendor_ntn"] = {"value": f"{m.group(1)}-{m.group(2)}", "raw": txt, "idx": c["idx"], "rank": 0}
                break
    return found


ISSUERS = 20  # the first entries of KNOWN are bill issuers (utilities, telcos); the rest are shops


def vendor(words, model_vendor=None, top_frac=0.35):
    """The official name of a known issuer printed on the page, when it should replace the model's
    reading: a utility/telco named at the top (or twice anywhere), or a big store when the model
    found no vendor, or when the model's own vendor text is that store's name."""
    if not words:
        return None
    H = max(w["b"][3] for w in words) or 1
    top = " ".join(w["t"] for w in words if w["b"][1] < top_frac * H).lower()
    allt = " ".join(w["t"] for w in words).lower()
    mv = (model_vendor or "").lower()
    for k, (name, pats) in enumerate(KNOWN):
        issuer = k < ISSUERS
        on_top = any(re.search(p, top) for p in pats)
        twice = sum(len(re.findall(p, allt)) for p in pats) >= 2
        in_model = bool(mv) and any(re.search(p, mv) for p in pats)
        if issuer and (on_top or twice) and (not mv or in_model or not _looks_like_company(mv)):
            return name
        if not issuer and on_top and not mv:
            return name
    return None


def issuer_of(name):
    """Official name of a known issuer if `name` is one of its spellings, else None."""
    low = (name or "").lower()
    for official, pats in KNOWN:
        if low == official.lower() or any(re.search(p, low) for p in pats):
            return official
    return None


def _looks_like_company(s):
    return bool(re.search(r"(ltd|limited|pvt|traders|store|sons|co\.|company|enterprises|industries|mart)", s))


def doc_type(words):
    t = " ".join(w["t"] for w in words)
    b, r, i = len(BILL_WORDS.findall(t)), len(RECEIPT_WORDS.findall(t)), len(INVOICE_WORDS.findall(t))
    if b >= 2 and b > r:
        return "bill"
    return None
