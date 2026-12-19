"""Turn tagged words into a clean record, then check the maths.

decode()    BIO tags + probabilities -> field spans
normalise   dates -> ISO, amounts -> float (with OCR digit fixes)
items()     ITEM_* words on the same line -> rows
validate()  totals add up?  GST rate standard?  NTN valid?  dates sane?
rules()     keyword/regex baseline (used for comparison and as a fallback)
"""
from __future__ import annotations

import re
from datetime import date, datetime, timedelta

from model import TAGS

SINGLE = ["VENDOR", "VENDOR_NTN", "VENDOR_ADDR", "INV_NO", "DATE", "DUE_DATE", "CUSTOMER",
          "SUBTOTAL", "TAX", "DISCOUNT", "TOTAL"]
AMOUNT_FIELDS = {"SUBTOTAL", "TAX", "DISCOUNT", "TOTAL", "ITEM_PRICE", "ITEM_AMT", "ITEM_QTY"}
FIELD_NAMES = {"VENDOR": "vendor", "VENDOR_NTN": "vendor_ntn", "VENDOR_ADDR": "vendor_addr",
               "INV_NO": "inv_no", "DATE": "date", "DUE_DATE": "due_date", "CUSTOMER": "customer",
               "SUBTOTAL": "subtotal", "TAX": "tax", "DISCOUNT": "discount", "TOTAL": "total"}

# --------------------------------------------------------------------------- normalisers
DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "l": "1", "I": "1", "i": "1", "|": "1",
                           "!": "1", "S": "5", "s": "5", "B": "8", "Z": "2", "z": "2", "g": "9", "q": "9", "G": "6"})


def parse_amount(s: str):
    if s is None:
        return None
    t = s.strip()
    t = re.sub(r"(?i)^(rs\.?|pkr|rm|\$|usd)\s*", "", t)
    t = re.sub(r"(?i)(/-|=|-)$", "", t).strip()
    t = t.replace(" ", "")
    # OCR letter/digit confusions only when the token is mostly digits
    if sum(ch.isdigit() for ch in t) >= max(1, len(t) * 0.6):
        t = t.translate(DIGIT_FIX)
    t = re.sub(r"[^\d.,]", "", t)
    if not t or not any(ch.isdigit() for ch in t):
        return None
    # decide decimal separator: last . or , followed by exactly 1-2 digits
    m = re.search(r"[.,](\d{1,2})$", t)
    if m and not re.search(r",\d{3}$", t):
        whole, frac = t[: m.start()], m.group(1)
        whole = re.sub(r"[.,]", "", whole)
        t = f"{whole}.{frac}"
    else:
        t = re.sub(r"[.,]", "", t)
    try:
        return float(t)
    except ValueError:
        return None


MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}


def parse_date(s: str):
    if not s:
        return None
    t = s.strip().strip(",.:;")
    # OCR reads 0 as O/o; swap only when it touches a digit, so "Oct" stays a month
    t = re.sub(r"(?<=\d)[Oo]|[Oo](?=\d)", "0", t)
    t = re.sub(r"\s+", " ", t)
    # yyyy-mm-dd
    m = re.search(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", t)
    if m:
        y, mo, d = map(int, m.groups())
        return _mk(y, mo, d)
    # dd-mm-yyyy / dd/mm/yy (day first, Pakistani and Malaysian convention)
    m = re.search(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})", t)
    if m:
        d, mo, y = map(int, m.groups())
        if y < 100:
            y += 2000
        if mo > 12 and d <= 12:
            d, mo = mo, d
        return _mk(y, mo, d)
    # 14 Sep 2026 / 14-Sep-26 / Sep 14, 2026
    m = re.search(r"(\d{1,2})[-\s.]?([A-Za-z]{3,9})[-\s.,]*(\d{2,4})", t)
    if m and m.group(2)[:3].lower() in MONTHS:
        d, mo, y = int(m.group(1)), MONTHS[m.group(2)[:3].lower()], int(m.group(3))
        return _mk(y + 2000 if y < 100 else y, mo, d)
    m = re.search(r"([A-Za-z]{3,9})[-\s.]?(\d{1,2})[,\s]+(\d{2,4})", t)
    if m and m.group(1)[:3].lower() in MONTHS:
        mo, d, y = MONTHS[m.group(1)[:3].lower()], int(m.group(2)), int(m.group(3))
        return _mk(y + 2000 if y < 100 else y, mo, d)
    return None


def _mk(y, mo, d):
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return None


# digits OCR mixes up on receipts and scans
CONFUSE = {"0": "689", "1": "7", "2": "7", "3": "8", "5": "6", "6": "05", "7": "12", "8": "0369", "9": "8"}


def fix_year(iso: str, ahead_days: int = 3, today=None):
    """Keep a sane ISO date; swap one look-alike digit of an impossible year
    (before 2000 or past today + ahead_days), else return None."""
    today = today or date.today()
    try:
        d = date.fromisoformat(iso)
    except ValueError:
        return None
    latest = today + timedelta(days=ahead_days)
    ok = lambda x: date(2000, 1, 1) <= x <= latest
    if ok(d) or d.year == today.year:  # a few days ahead is a wrong date, not a wrong year
        return iso
    y = str(d.year)
    cands = []
    for i, ch in enumerate(y):
        for alt in CONFUSE.get(ch, ""):
            try:
                x = d.replace(year=int(y[:i] + alt + y[i + 1:]))
            except ValueError:
                continue
            if ok(x):
                cands.append(x)
    return max(cands).isoformat() if cands else None  # the most recent plausible reading


def clean_text(s: str) -> str:
    s = re.sub(r"\s+", " ", s or "").strip(" :;,#-")
    return s


def clean_ntn(s: str):
    digits = re.sub(r"\D", "", (s or "").translate(DIGIT_FIX))
    if len(digits) == 8:
        return f"{digits[:7]}-{digits[7]}"
    return clean_text(s) or None


# --------------------------------------------------------------------------- decoding
def decode(words, tag_ids, probs):
    """-> {field: [span,...]} where span = {'text','idx':[...],'conf'}"""
    spans = {}
    cur = None
    for i, (wd, tid) in enumerate(zip(words, tag_ids)):
        tag = TAGS[tid]
        if tag == "O":
            cur = None
            continue
        bi, f = tag.split("-", 1)
        if bi == "I" and cur and cur["field"] == f:
            cur["idx"].append(i)
            cur["p"].append(probs[i])
            continue
        cur = {"field": f, "idx": [i], "p": [probs[i]]}
        spans.setdefault(f, []).append(cur)
    out = {}
    for f, ss in spans.items():
        out[f] = [{"text": " ".join(words[k]["t"] for k in s["idx"]), "idx": s["idx"],
                   "conf": float(sum(s["p"]) / len(s["p"]))} for s in ss]
    return out


def pick(spans, field):
    ss = spans.get(field) or []
    if not ss:
        return None
    if field == "VENDOR_ADDR":  # address often spans several lines: join all address spans near the best
        ss = sorted(ss, key=lambda s: s["idx"][0])
        best = max(ss, key=lambda s: s["conf"] * len(s["idx"]))
        group = [s for s in ss if abs(s["idx"][0] - best["idx"][0]) < 40]
        return {"text": " ".join(s["text"] for s in group), "idx": [k for s in group for k in s["idx"]],
                "conf": sum(s["conf"] for s in group) / len(group)}
    if field == "TOTAL":  # prefer the largest confident candidate
        ss = sorted(ss, key=lambda s: (round(s["conf"], 1), parse_amount(s["text"]) or 0), reverse=True)
        return ss[0]
    return max(ss, key=lambda s: s["conf"] * (1 + 0.05 * len(s["idx"])))


def items(words, spans):
    """Group ITEM_* spans by visual line into rows.

    Two-line receipts put the description on one line and "qty x price  amount"
    on the next; such a numbers-only line is merged into the row above it."""
    KEY = {"ITEM_DESC": "desc", "ITEM_QTY": "qty", "ITEM_PRICE": "price", "ITEM_AMT": "amount"}
    by_line = {}
    for f in KEY:
        for s in spans.get(f, []):
            ln = words[s["idx"][0]].get("vl", 0)
            by_line.setdefault(ln, []).append((words[s["idx"][0]]["b"][0], f, s))
    rows = []
    for ln in sorted(by_line):
        r = {"idx": [], "conf": [], "line": ln}
        for x, f, s in sorted(by_line[ln], key=lambda p: p[0]):
            k = KEY[f]
            if k == "desc":
                r["desc"] = clean_text((r.get("desc", "") + " " + s["text"]).strip())
            elif k not in r:
                v = parse_amount(s["text"])
                if v is not None:
                    r[k] = v
            r["idx"] += s["idx"]
            r["conf"].append(s["conf"])
        prev = rows[-1] if rows else None
        if (prev is not None and "desc" not in r and "amount" not in prev and "qty" not in prev
                and ln - prev["line"] == 1):
            for k in ("qty", "price", "amount"):
                if k in r:
                    prev[k] = r[k]
            prev["idx"] += r["idx"]
            prev["conf"] += r["conf"]
            prev["line"] = ln
            continue
        rows.append(r)
    out = []
    for r in rows:
        if not r.get("desc") and "amount" not in r:
            continue
        q, p, a = r.get("qty"), r.get("price"), r.get("amount")
        if a is None and q is not None and p is not None:
            a = round(q * p, 2)
        if p is None and q and a is not None:
            p = round(a / q, 2)
        if q is None and p and a is not None and abs(round(a / p) * p - a) < 0.01 * a + 0.01:
            q = round(a / p)
        out.append({"desc": r.get("desc") or "", "qty": q, "price": p, "amount": a, "idx": r["idx"],
                    "conf": round(sum(r["conf"]) / len(r["conf"]), 3)})
    return out


def build_record(words, tag_ids, probs, doc_type, doc_conf):
    spans = decode(words, tag_ids, probs)
    rec = {"doc_type": doc_type, "doc_type_conf": round(doc_conf, 3), "fields": {}}
    for f in SINGLE:
        s = pick(spans, f)
        if not s:
            continue
        raw = clean_text(s["text"])
        if f in ("DATE", "DUE_DATE"):
            val = parse_date(raw)
        elif f in AMOUNT_FIELDS:
            val = parse_amount(raw)
        elif f == "VENDOR_NTN":
            val = clean_ntn(raw)
        else:
            val = raw
        if val is None or val == "":
            continue
        rec["fields"][FIELD_NAMES[f]] = {"value": val, "raw": raw, "conf": round(s["conf"], 3), "idx": s["idx"]}
    rec["items"] = items(words, spans)
    if USE_LABELS:
        second_opinion(rec, words)
    rec["checks"], rec["repairs"] = validate(rec)
    return rec


USE_LABELS = True
# fields where a strongly labelled printed value ("Invoice #", "Grand Total", "Due Date") wins over the
# model when the two disagree; chosen on the held-out sets (see evalfull.py)
OVERRIDE = {}
LABEL_FIELDS = {"total": "TOTAL", "date": "DATE", "due_date": "DUE_DATE", "inv_no": "INV_NO",
                "vendor_ntn": "VENDOR_NTN", "tax": "TAX"}


def _agree(k, a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) < 0.011
    n = lambda x: re.sub(r"[^A-Z0-9]", "", str(x).upper())
    return n(a) == n(b)


def second_opinion(rec, words):
    """Fill gaps (and fix impossible values) from printed "Label: value" pairs and known issuers."""
    import keyvals
    F = rec["fields"]
    kv = keyvals.read(words)
    for k, got in kv.items():
        have = F.get(k)
        bad = have is not None and k == "vendor_ntn" and not re.fullmatch(r"\d{7}-\d", str(have["value"]))
        if have is not None and k in OVERRIDE and got.get("rank", 9) <= OVERRIDE[k] and not _agree(k, have["value"], got["value"]):
            bad = True
        if have is None or bad:
            F[k] = {"value": got["value"], "raw": clean_text(got["raw"]), "conf": 0.7, "idx": got["idx"], "via": "label"}
    known = keyvals.vendor(words, F.get("vendor", {}).get("value"))
    if known:
        v = F.get("vendor")
        F["vendor"] = {"value": known, "raw": v["raw"] if v else known, "conf": max(0.9, v["conf"] if v else 0),
                       "idx": v["idx"] if v else [], "via": "known"}
    dt = keyvals.doc_type(words)
    if dt and dt != rec["doc_type"]:
        rec["doc_type"], rec["doc_type_conf"] = dt, 0.9


# --------------------------------------------------------------------------- validation
STD_RATES = [18, 17, 16, 15, 13, 5]


def _v(rec, k):
    f = rec["fields"].get(k)
    return f["value"] if f else None


def validate(rec):
    checks, repairs = [], []
    F = rec["fields"]
    sub, tax, disc, tot = (_v(rec, k) for k in ("subtotal", "tax", "discount", "total"))
    its = rec["items"]
    near = lambda a, b, tol=0.011: a is not None and b is not None and abs(a - b) <= max(1.0, tol * max(abs(a), abs(b)))

    # 1. line items add up
    if its and all(i.get("amount") is not None for i in its):
        s = round(sum(i["amount"] for i in its), 2)
        target = sub if sub is not None else tot
        if target is not None:
            checks.append({"id": "items_sum", "label": "Line items add up", "ok": near(s, target),
                           "detail": f"items {s:,.2f} vs {'subtotal' if sub is not None else 'total'} {target:,.2f}"})
        bad = [i for i in its if i.get("qty") and i.get("price") and i.get("amount") and not near(i["qty"] * i["price"], i["amount"], 0.02)]
        checks.append({"id": "rows", "label": "Qty × rate = amount on every row", "ok": not bad,
                       "detail": f"{len(bad)} row(s) don't multiply out" if bad else f"{len(its)} rows OK"})
        if sub is None and len(its) > 0 and tot is not None and tax is not None and near(s + tax - (disc or 0), tot):
            F["subtotal"] = {"value": s, "raw": "", "conf": 0.5, "idx": [], "computed": True}
            sub = s
            repairs.append("Subtotal filled in from the line items")

    # 2. subtotal - discount + tax = total (or tax already included)
    if sub is not None and tot is not None:
        exp = sub - (disc or 0) + (tax or 0)
        ok = near(exp, tot) or near(sub - (disc or 0), tot)  # GST-inclusive receipts
        extra = ""
        if not ok and rec.get("doc_type") == "bill" and exp <= tot <= exp * 1.6 + 1:
            # utility bills add withholding tax, duties, arrears and fees on top of the sales tax
            ok, extra = True, f" (+ {tot - exp:,.2f} other taxes, duties or arrears)"
        checks.append({"id": "total_math", "label": "Subtotal + tax = total", "ok": ok,
                       "detail": f"{sub:,.2f} − {disc or 0:,.2f} + {tax or 0:,.2f} = {exp:,.2f} vs total {tot:,.2f}{extra}"})
    elif tot is None and sub is not None and re.fullmatch(r"(?i)(rs\.?\s*)?[\d,]+(\.\d{1,2})?(/-)?", F["subtotal"]["raw"] or ""):
        exp = sub - (disc or 0) + (tax or 0)
        F["total"] = {"value": round(exp, 2), "raw": "", "conf": 0.5, "idx": [], "computed": True}
        repairs.append("Total was unreadable: computed from subtotal and tax")

    # 2b. the amount is believable for this kind of paper (a bakery receipt is not Rs 3 crore)
    tot = _v(rec, "total")
    if tot is not None:
        cap = {"receipt": 2_000_000, "bill": 50_000_000}.get(rec.get("doc_type"), 500_000_000)
        ok = 0 < tot <= cap
        checks.append({"id": "amount", "label": "Total is a believable amount", "ok": ok,
                       "detail": f"{tot:,.2f}" + ("" if ok else f" (over {cap:,} for a {rec.get('doc_type')})")})

    # 3. GST rate is a real Pakistani rate
    if tax and sub and rec.get("doc_type") != "bill":  # bills mix FED, GST and duties at their own rates
        base = sub - (disc or 0)
        rate = 100 * tax / base if base else 0
        incl = 100 * tax / (base - tax) if base > tax else 0
        hit = next((r for r in STD_RATES if abs(rate - r) < 0.35 or abs(incl - r) < 0.35), None)
        checks.append({"id": "gst_rate", "label": "Sales-tax rate is a standard rate", "ok": hit is not None,
                       "detail": f"{rate:.1f}% of taxable amount" + (f" (= {hit}% GST)" if hit else "")})
        rec["tax_rate"] = hit if hit else round(rate, 1)

    # 4. NTN format
    n = _v(rec, "vendor_ntn")
    if n:
        checks.append({"id": "ntn", "label": "Vendor NTN looks valid (1234567-8)",
                       "ok": bool(re.fullmatch(r"\d{7}-\d", n)), "detail": n})
    # 5. dates (an impossible year is usually one misread digit: 2625 -> 2025, 2028 -> 2026)
    for k, ahead in (("date", 3), ("due_date", 400)):
        v = _v(rec, k)
        if v:
            fixed = fix_year(v, ahead)
            if fixed != v:
                F[k]["value"] = fixed
                F[k]["conf"] = min(F[k]["conf"], 0.5)
                repairs.append(f"{'Due date' if k == 'due_date' else 'Date'} year looked misread ({v[:4]}): read as {fixed[:4] if fixed else 'unknown'}")
                if not fixed:
                    del F[k]
    d, due = _v(rec, "date"), _v(rec, "due_date")
    if d:
        try:
            dd = datetime.fromisoformat(d).date()
            ok = date(2000, 1, 1) <= dd <= date.today()
            checks.append({"id": "date", "label": "Document date is plausible", "ok": ok,
                           "detail": dd.strftime("%d %b %Y") + ("" if ok else " (in the future?)")})
        except ValueError:
            pass
    if d and due:
        checks.append({"id": "due", "label": "Due date is after the document date", "ok": due >= d,
                       "detail": f"{d} → {due}"})
    return checks, repairs


# --------------------------------------------------------------------------- rules baseline
def rules(words):
    """Keyword + regex extractor (what most quick OCR scripts do). Baseline only."""
    from model import assign_lines
    assign_lines(words)
    lines = {}
    for i, w in enumerate(words):
        lines.setdefault(w["vl"], []).append(i)
    L = [" ".join(words[i]["t"] for i in idx) for _, idx in sorted(lines.items())]
    rec = {}
    if L:
        rec["vendor"] = clean_text(L[0])
    for ln in L:
        d = parse_date(ln)
        if d and "date" not in rec and not re.search(r"(?i)due", ln):
            rec["date"] = d
    best = None
    for ln in L:
        low = ln.lower()
        if "total" in low and "sub" not in low:
            nums = [parse_amount(t) for t in ln.split()]
            nums = [n for n in nums if n]
            if nums:
                best = nums[-1]
    if best is None:
        allnums = [parse_amount(w["t"]) for w in words]
        allnums = [n for n in allnums if n and n < 1e9]
        best = max(allnums) if allnums else None
    if best is not None:
        rec["total"] = best
    for ln in L:
        m = re.search(r"\b(\d{7}-\d)\b", ln)
        if m:
            rec["vendor_ntn"] = m.group(1)
            break
    for ln in L:
        m = re.search(r"(?i)(invoice|inv|bill|receipt|ref)\s*(no|#|number)?\.?\s*[:#]?\s*([A-Z0-9][A-Z0-9/-]{2,})", ln)
        if m:
            rec["inv_no"] = m.group(3)
            break
    if len(L) > 1:
        rec["vendor_addr"] = clean_text(L[1])
    return rec
