"""Synthetic Pakistani business documents with word-level ground truth.

Three kinds of document:
  invoice  - A4 tax / commercial invoice (vendor, NTN, items, GST, totals)
  receipt  - thermal shop receipt (FBR POS style)
  bill     - utility / service bill (reference no, due date, payable amounts)

Every word that is drawn is recorded with its box and its field label, so the
same render can be used for (a) training directly on ground-truth tokens and
(b) OCR'ing the pixels and transferring the labels to the OCR words.

All companies, people and numbers are invented.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FIELDS = [
    "VENDOR", "VENDOR_NTN", "VENDOR_ADDR", "INV_NO", "DATE", "DUE_DATE",
    "CUSTOMER", "SUBTOTAL", "TAX", "DISCOUNT", "TOTAL",
    "ITEM_DESC", "ITEM_QTY", "ITEM_PRICE", "ITEM_AMT",
]
DOC_TYPES = ["invoice", "receipt", "bill"]

FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/freefont",
             "/usr/share/fonts/opentype/urw-base35", "/usr/share/fonts/truetype"]
SANS = ["DejaVuSans.ttf", "FreeSans.ttf", "NimbusSans-Regular.otf", "URWGothic-Book.otf"]
SANS_BOLD = ["DejaVuSans-Bold.ttf", "FreeSansBold.ttf", "NimbusSans-Bold.otf", "URWGothic-Demi.otf"]
SERIF = ["DejaVuSerif.ttf", "FreeSerif.ttf", "C059-Roman.otf", "NimbusRoman-Regular.otf"]
SERIF_BOLD = ["DejaVuSerif-Bold.ttf", "FreeSerifBold.ttf", "C059-Bold.otf", "NimbusRoman-Bold.otf"]
MONO = ["DejaVuSansMono.ttf", "FreeMono.ttf", "NimbusMonoPS-Regular.otf"]
MONO_BOLD = ["DejaVuSansMono-Bold.ttf", "FreeMonoBold.ttf", "NimbusMonoPS-Bold.otf"]


@lru_cache(None)
def _font_path(name: str) -> str | None:
    for d in FONT_DIRS:
        for p in Path(d).rglob(name):
            return str(p)
    return None


@lru_cache(None)
def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(_font_path(name), size)


def pick_font(rng, family):
    names = [n for n in family if _font_path(n)]
    return rng.choice(names)


# --------------------------------------------------------------------------- data pools
PREFIX = ["Al-Noor", "Crescent", "Indus", "Ravi", "Margalla", "Shaheen", "Mehran", "Khyber",
          "Sapphire", "Falcon", "Zam Zam", "Askari", "Iqbal", "Madina", "Sitara", "Noor",
          "Haider", "Faisal", "Kohinoor", "Bismillah", "United", "Star", "Royal", "Green Valley",
          "Chenab", "Jhelum", "Hamza", "Usman", "Anwar", "Bilal", "Rehman", "Ittefaq", "Pioneer",
          "Prime", "Galaxy", "Unique", "Al-Fatah", "Al-Karam", "City", "Metro", "Capital",
          "Pak-Gulf", "Saeed", "Tariq", "Zubair", "Qasim", "Mughal", "Sheikh", "Rafiq", "Kashmir",
          "Hilal", "Ghazi", "Nishat", "Samad", "Barkat", "Raza", "Ahmed", "Nawab", "Afzal", "Taj"]
SUFFIX = {
    "Office supplies": ["Stationers", "Paper Mart", "Office Solutions", "Book Depot"],
    "IT & software": ["Tech Solutions", "Computers", "IT Services", "Networks", "Digital"],
    "Raw material": ["Steel Mills", "Chemicals", "Polymers", "Textiles", "Cotton Traders"],
    "Packaging": ["Packaging (Pvt) Ltd", "Cartons", "Packages", "Plastic Industries"],
    "Logistics": ["Logistics", "Goods Transport", "Cargo Services", "Movers"],
    "Maintenance": ["Engineering Works", "Electric Store", "Hardware Store", "Builders"],
    "Food & catering": ["Caterers", "Foods (Pvt) Ltd", "Sweets & Bakers", "Restaurant"],
    "Printing": ["Printing Press", "Printers", "Graphics", "Advertising"],
    "Fuel": ["Filling Station", "Petroleum Services", "Fuels"],
    "Medical": ["Pharma", "Medical Store", "Surgical Co."],
    "Auto": ["Auto Parts", "Motors", "Tyre House"],
}
ENTITY = ["", "", "Traders", "Enterprises", "& Co.", "& Sons", "Trading Co.", "International",
          "Corporation", "(SMC-Pvt) Ltd", "(Pvt) Ltd"]

ITEMS = {
    "Office supplies": [("A4 Paper Ream 80gsm", 1450, 2400), ("Ball Pen Box (50)", 600, 1100),
                        ("Stapler Heavy Duty", 650, 1600), ("File Cover", 40, 120),
                        ("Printer Toner 85A", 3200, 9500), ("Register 200 pages", 180, 450),
                        ("Whiteboard Marker Set", 350, 900), ("Envelope Pack", 250, 700),
                        ("Sticky Notes", 120, 380), ("Calculator CASIO", 1500, 4800)],
    "IT & software": [("Laptop Core i5 16GB", 145000, 240000), ("LED Monitor 24in", 28000, 52000),
                      ("Wireless Mouse", 1200, 4500), ("Keyboard USB", 1100, 3800),
                      ("Network Switch 24 Port", 18000, 55000), ("Cat6 Cable Box", 9500, 21000),
                      ("SSD 512GB", 9000, 17000), ("UPS 1KVA", 16000, 32000),
                      ("Windows License", 6000, 35000), ("Annual Support Contract", 30000, 180000),
                      ("Website Hosting (1 yr)", 9000, 45000), ("CCTV Camera 4MP", 6500, 16000)],
    "Raw material": [("MS Sheet 16 Gauge", 210000, 420000), ("Cotton Yarn 30s (bag)", 38000, 62000),
                     ("Caustic Soda (kg)", 140, 260), ("PVC Resin (bag)", 11000, 19000),
                     ("Steel Bar 12mm (ton)", 230000, 290000), ("Dye Chemical (kg)", 900, 2600),
                     ("Polyester Fabric (m)", 260, 700), ("Copper Wire (kg)", 2600, 3900)],
    "Packaging": [("Corrugated Carton 5 Ply", 55, 190), ("Shrink Wrap Roll", 2800, 6500),
                  ("Packing Tape", 140, 320), ("Polybag Printed (kg)", 520, 980),
                  ("Labels Roll", 900, 2300), ("Pallet Wooden", 1800, 4200)],
    "Logistics": [("Freight Lahore-Karachi", 65000, 140000), ("Loading / Unloading", 3000, 12000),
                  ("Local Delivery", 1500, 6500), ("Container 20ft Haulage", 45000, 95000),
                  ("Courier Charges", 250, 2400), ("Warehouse Rent (month)", 60000, 240000)],
    "Maintenance": [("AC Service", 2500, 6000), ("Electrician Labour", 1500, 5000),
                    ("LED Panel Light", 1100, 2900), ("Paint 16L Bucket", 9500, 22000),
                    ("Plumbing Work", 2000, 9000), ("Generator Service", 6000, 25000),
                    ("Cement Bag", 1250, 1550), ("Door Lock Set", 1600, 5200)],
    "Food & catering": [("Lunch Box", 450, 950), ("Tea & Biscuits (per head)", 120, 300),
                        ("Chicken Biryani (kg)", 1600, 2800), ("Mineral Water 19L", 220, 350),
                        ("Event Catering (head)", 1200, 3500), ("Mithai (kg)", 1400, 2800)],
    "Printing": [("Visiting Cards (box)", 900, 2500), ("Flex Banner (sq ft)", 45, 120),
                 ("Brochure Printing (100)", 4500, 14000), ("Letterhead Printing (ream)", 3500, 8500),
                 ("Standee", 3500, 9000), ("Invoice Book Printing", 900, 2200)],
    "Fuel": [("Petrol (litre)", 255, 285), ("Diesel HSD (litre)", 260, 290),
             ("Engine Oil 4L", 6500, 12500), ("Car Wash", 600, 1500)],
    "Medical": [("Panadol 500mg (strip)", 35, 60), ("First Aid Kit", 2500, 6500),
                ("Surgical Mask Box", 350, 900), ("Hand Sanitizer 500ml", 450, 950),
                ("BP Apparatus", 3500, 9000)],
    "Auto": [("Tyre 195/65 R15", 18000, 32000), ("Battery 70Ah", 21000, 34000),
             ("Brake Pads Set", 3200, 9500), ("Oil Filter", 650, 1800), ("Wheel Alignment", 1200, 2500)],
}
SHOP_ITEMS = [("Milk 1L", 230, 300), ("Bread Large", 160, 240), ("Eggs (dozen)", 300, 420),
              ("Cooking Oil 5L", 2600, 3400), ("Sugar 1kg", 140, 175), ("Tea 475g", 900, 1400),
              ("Rice 5kg", 1500, 2600), ("Atta 10kg", 1100, 1700), ("Shampoo 360ml", 750, 1350),
              ("Soap Pack (3)", 380, 650), ("Detergent 1kg", 520, 880), ("Biscuits", 50, 150),
              ("Juice 1L", 280, 420), ("Yogurt 1kg", 260, 360), ("Chicken (kg)", 650, 900),
              ("Coke 1.5L", 170, 230), ("Toothpaste", 220, 450), ("Tissue Box", 160, 320),
              ("Daal Chana 1kg", 280, 420), ("Spices Mix", 120, 250), ("Ketchup 800g", 380, 560),
              ("Chips Large", 100, 200), ("Diapers Pack", 1800, 3900), ("Mineral Water 1.5L", 90, 130)]
SHOP_TYPES = ["Mart", "Super Store", "Cash & Carry", "Bakers", "Pharmacy", "General Store",
              "Departmental Store", "Grocers", "Hyper Market"]
CITIES = ["Lahore", "Karachi", "Islamabad", "Rawalpindi", "Faisalabad", "Multan", "Peshawar",
          "Sialkot", "Gujranwala", "Hyderabad", "Quetta", "Sargodha", "Bahawalpur", "Sahiwal"]
AREAS = ["Gulberg III", "Model Town", "Johar Town", "DHA Phase 5", "Blue Area", "F-7 Markaz",
         "Saddar", "Clifton Block 4", "SITE Area", "Korangi Industrial Area", "Sundar Industrial Estate",
         "Hall Road", "Anarkali", "Bahria Town", "G-9 Markaz", "Satellite Town", "Cantt",
         "Township", "Gulshan-e-Iqbal", "North Nazimabad", "Faisal Town", "Kotwali Road",
         "Ferozepur Road", "GT Road", "Small Industrial Estate", "Shahrah-e-Faisal", "I-9 Industrial Area"]
FIRST = ["Ahmed", "Ali", "Usman", "Bilal", "Hamza", "Saad", "Fahad", "Imran", "Kamran", "Zeeshan",
         "Ayesha", "Fatima", "Sana", "Hira", "Maryam", "Nadia", "Rabia", "Asad", "Junaid", "Waqas",
         "Adeel", "Faisal", "Shahid", "Tariq", "Naveed", "Owais", "Hassan", "Zainab", "Amna", "Iqra"]
LAST = ["Khan", "Ahmed", "Malik", "Butt", "Sheikh", "Chaudhry", "Qureshi", "Siddiqui", "Raza",
        "Hussain", "Javed", "Iqbal", "Mirza", "Awan", "Rana", "Bhatti", "Gill", "Akhtar", "Shah", "Abbasi"]
CLIENT_CO = ["Lahore Grammar Builders", "Sunrise Textiles (Pvt) Ltd", "Bright Future School",
             "Northern Agro Farms", "Cityline Developers", "Medicare Hospital", "Skyline Apparel",
             "Evergreen Foods", "Paktron Electronics", "Blue Ocean Exports", "Hilltop Pharma",
             "Fresh Valley Dairy", "Alpha Motors", "Sigma Consultants", "Orbit Logistics",
             "Vertex Software House", "Golden Grain Mills", "Mehran Hotels", "Ravi Garments",
             "Crescent Steel Works", "Unity Marketing", "Cedar Interiors", "Prism Media"]
UTILITIES = [("Metro Electric Supply Co.", "electric"), ("Ravi Power Distribution Co.", "electric"),
             ("Indus Gas Company Ltd", "gas"), ("Capital Water & Sanitation Board", "water"),
             ("NetLink Broadband", "internet"), ("SkyWave Fibre", "internet"),
             ("Margalla Power Co.", "electric"), ("Sui Valley Gas Ltd", "gas")]

DATE_FMTS = ["%d-%m-%Y", "%d/%m/%Y", "%d %b %Y", "%b %d, %Y", "%Y-%m-%d", "%d-%b-%y",
             "%d.%m.%Y", "%d %B %Y", "%d-%b-%Y"]


def fmt_date(rng, d: date, fmt=None) -> str:
    f = fmt or rng.choice(DATE_FMTS)
    return d.strftime(f)


def fmt_amount(rng, x: float, style=None) -> str:
    style = style or rng.choice(["comma2", "comma2", "comma0", "plain2", "plain0", "comma0dash"])
    if style == "comma2":
        return f"{x:,.2f}"
    if style == "comma0":
        return f"{x:,.0f}"
    if style == "plain2":
        return f"{x:.2f}"
    if style == "plain0":
        return f"{x:.0f}"
    return f"{x:,.0f}/-"


def ntn(rng):
    return f"{rng.randint(1000000, 9999999)}-{rng.randint(0, 9)}"


def strn(rng):
    return f"{rng.randint(10, 32)}-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}-{rng.randint(100, 999)}-{rng.randint(10, 99)}"


def phone(rng):
    if rng.random() < 0.5:
        return f"03{rng.randint(0, 4)}{rng.randint(0, 9)}-{rng.randint(1000000, 9999999)}"
    code = rng.choice(["042", "021", "051", "041", "061", "091"])
    return f"{code}-{rng.randint(3000000, 9999999)}"


def address(rng):
    kind = rng.random()
    a, c = rng.choice(AREAS), rng.choice(CITIES)
    if kind < 0.33:
        return f"Plot {rng.randint(1, 250)}, {a}, {c}"
    if kind < 0.66:
        return f"Shop # {rng.randint(1, 80)}, {rng.choice(['Main Market', 'Main Boulevard', 'Commercial Area', 'Plaza'])}, {a}, {c}"
    return f"Office {rng.randint(1, 40)}, {rng.choice(['1st Floor', '2nd Floor', 'Ground Floor'])}, {a}, {c}"


def person(rng):
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def make_vendor(rng, category=None):
    category = category or rng.choice(list(SUFFIX))
    name = f"{rng.choice(PREFIX)} {rng.choice(SUFFIX[category])}"
    ent = rng.choice(ENTITY)
    if ent and not name.endswith("Ltd"):
        name = f"{name} {ent}" if ent.startswith(("(", "&")) or rng.random() < 0.4 else name
    return {"name": name, "category": category, "ntn": ntn(rng), "strn": strn(rng),
            "address": address(rng), "phone": phone(rng)}


# --------------------------------------------------------------------------- canvas
@dataclass
class Word:
    text: str
    box: tuple  # x0, y0, x1, y1 in page pixels
    label: str = "O"
    inst: int = -1  # instance id, so B/I tags split repeated fields


@dataclass
class Canvas:
    w: int
    h: int
    bg: tuple = (255, 255, 255)
    words: list = field(default_factory=list)
    inst_counter: int = 0

    def __post_init__(self):
        self.img = Image.new("RGB", (self.w, self.h), self.bg)
        self.d = ImageDraw.Draw(self.img)

    def new_inst(self):
        self.inst_counter += 1
        return self.inst_counter

    def width(self, s, f):
        return self.d.textlength(s, font=f)

    def text(self, x, y, s, f, label="O", align="l", fill=(20, 20, 20), inst=None):
        """Draw s; record each whitespace word with label. Returns right x."""
        s = str(s)
        if not s:
            return x
        tw = self.width(s, f)
        if align == "r":
            x = x - tw
        elif align == "c":
            x = x - tw / 2
        self.d.text((x, y), s, font=f, fill=fill)
        if label != "O" and inst is None:
            inst = self.new_inst()
        cx = x
        space = self.width(" ", f)
        for part in s.split(" "):
            if part:
                pw = self.width(part, f)
                bb = f.getbbox(part)
                self.words.append(Word(part, (cx + bb[0], y + bb[1], cx + bb[2], y + bb[3]),
                                       label, inst if label != "O" else -1))
                cx += pw
            cx += space
        return x + tw

    def line(self, x0, y0, x1, y1, fill=(60, 60, 60), width=1):
        self.d.line((x0, y0, x1, y1), fill=fill, width=width)

    def rect(self, box, fill=None, outline=None, width=1):
        self.d.rectangle(box, fill=fill, outline=outline, width=width)


def wrap(c: Canvas, s, f, maxw):
    out, cur = [], ""
    for w in s.split(" "):
        t = (cur + " " + w).strip()
        if c.width(t, f) <= maxw or not cur:
            cur = t
        else:
            out.append(cur)
            cur = w
    if cur:
        out.append(cur)
    return out


def labelled(c, x, y, key, value, fk, fv, label, rng, gap=None, align="l", sep=None):
    """'Key: value' pair where only value is labelled."""
    sep = sep if sep is not None else rng.choice([":", ":", "", " #", " :"])
    k = f"{key}{sep}"
    if align == "r":
        c.text(x, y, value, fv, label, align="r")
        vx = x - c.width(value, fv) - (gap or 12)
        c.text(vx, y, k, fk, align="r")
        return
    xr = c.text(x, y, k, fk)
    c.text(xr + (gap if gap is not None else 10), y, value, fv, label)


# --------------------------------------------------------------------------- items
def make_items(rng, vendor, n):
    pool = ITEMS[vendor["category"]] if vendor["category"] in ITEMS else ITEMS["Office supplies"]
    chosen = rng.sample(pool, min(n, len(pool)))
    items = []
    for name, lo, hi in chosen:
        price = rng.uniform(lo, hi)
        price = round(price, -1) if price > 500 else round(price, 0)
        if price > 50000:
            qty = rng.choice([1, 1, 1, 2, 3])
        elif price > 5000:
            qty = rng.choice([1, 2, 2, 3, 4, 5, 6, 10])
        else:
            qty = rng.choice([1, 2, 3, 5, 6, 10, 12, 20, 24, 25, 50, 100])
        items.append({"desc": name, "qty": qty, "price": float(price), "amount": float(price * qty)})
    return items


def amount_words(n: int) -> str:
    ones = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    tens = "  twenty thirty forty fifty sixty seventy eighty ninety".split(" ")

    def two(x):
        if x < 20:
            return ones[x]
        return tens[x // 10] + ("" if x % 10 == 0 else "-" + ones[x % 10])

    def three(x):
        h, r = divmod(x, 100)
        s = (ones[h] + " hundred") if h else ""
        if r:
            s = (s + " " if s else "") + two(r)
        return s

    if n == 0:
        return "Zero"
    parts = []
    for div, name in ((10_000_000, "crore"), (100_000, "lac"), (1000, "thousand")):
        q, n = divmod(n, div)
        if q:
            parts.append(f"{three(q) if q < 1000 else str(q)} {name}")
    if n:
        parts.append(three(n))
    return ("Rupees " + " ".join(parts) + " only").replace("  ", " ").title()


# --------------------------------------------------------------------------- invoice
def render_invoice(rng: random.Random, vendor=None, d: date | None = None, items=None,
                   inv_no=None, customer=None, tax_rate=None, tamper=0.0, due_days=None):
    vendor = vendor or make_vendor(rng)
    d = d or date(2026, 1, 1) + timedelta(days=rng.randint(0, 270))
    items = items or make_items(rng, vendor, rng.choice([1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 9]))
    inv_no = inv_no or rng.choice([f"INV-{rng.randint(1000, 99999)}", f"{rng.randint(100, 9999)}",
                                   f"{vendor['name'][:2].upper()}/{d.year}/{rng.randint(10, 999):03d}",
                                   f"SI-{d.strftime('%y%m')}-{rng.randint(1, 999):03d}",
                                   f"{rng.randint(1, 99):02d}-{rng.randint(1000, 9999)}"])
    customer = customer or (rng.choice(CLIENT_CO) if rng.random() < 0.75 else person(rng))
    if tax_rate is None:
        tax_rate = rng.choice([18, 18, 18, 18, 17, 16, 15, 0, 0])
    subtotal = sum(i["amount"] for i in items)
    discount = round(subtotal * rng.choice([0.02, 0.05, 0.1]), 0) if rng.random() < 0.2 else 0.0
    tax = round((subtotal - discount) * tax_rate / 100, 2 if rng.random() < 0.5 else 0)
    total = subtotal - discount + tax + tamper  # tamper: a printed total that doesn't add up
    if due_days is not None:
        due = d + timedelta(days=due_days) if due_days >= 0 else None
    else:
        due = d + timedelta(days=rng.choice([0, 7, 15, 15, 30, 30, 45, 60])) if rng.random() < 0.6 else None

    W, H = 1240, 1754
    c = Canvas(W, H, bg=(255, 255, 255) if rng.random() < 0.8 else (252, 251, 246))
    serif = rng.random() < 0.3
    fam, famb = (SERIF, SERIF_BOLD) if serif else (SANS, SANS_BOLD)
    fn, fb = pick_font(rng, fam), pick_font(rng, famb)
    base = rng.randint(19, 24)
    F = lambda s=0: font(fn, base + s)
    B = lambda s=0: font(fb, base + s)
    accent = rng.choice([(20, 20, 20), (25, 60, 120), (120, 20, 30), (20, 90, 60), (70, 40, 110), (180, 90, 10)])
    M = rng.randint(70, 110)
    amt_style = rng.choice(["comma2", "comma2", "comma0", "plain2", "comma0dash"])
    A = lambda x: fmt_amount(rng, x, amt_style)
    dfmt = rng.choice(DATE_FMTS)

    # ---- header
    y = rng.randint(60, 110)
    hdr = rng.choice(["left", "center", "band"])
    title = rng.choice(["INVOICE", "SALES TAX INVOICE", "TAX INVOICE", "COMMERCIAL INVOICE", "BILL",
                        "Invoice", "CASH MEMO", "ESTIMATE / INVOICE"])
    vsize = rng.randint(14, 24)
    def fit(x0, size, title_font):  # a real letterhead never runs the name into the title
        room = W - M - c.width(title, title_font) - 40 - x0
        while size > -2 and c.width(vendor["name"], B(size)) > room:
            size -= 1
        return size

    if hdr == "band":
        c.rect((0, y - 30, W, y + 100), fill=accent)
        c.text(M, y, vendor["name"], B(fit(M, vsize, B(8))), "VENDOR", fill=(255, 255, 255))
        c.text(W - M, y + 6, title, B(8), align="r", fill=(255, 255, 255))
        y += 130
        lines = wrap(c, vendor["address"], F(-2), 700)
        inst = c.new_inst()
        for ln in lines:
            c.text(M, y, ln, F(-2), "VENDOR_ADDR", inst=inst)
            y += base + 6
    elif hdr == "center":
        c.text(W / 2, y, vendor["name"], B(vsize), "VENDOR", align="c", fill=accent)
        y += base + vsize + 14
        inst = c.new_inst()
        for ln in wrap(c, vendor["address"], F(-2), 900):
            c.text(W / 2, y, ln, F(-2), "VENDOR_ADDR", align="c", inst=inst)
            y += base + 6
        c.text(W / 2, y, f"Ph: {vendor['phone']}", F(-3), align="c")
        y += base + 20
        c.text(W / 2, y, title, B(6), align="c")
        y += base + 26
        c.line(M, y, W - M, y, fill=accent, width=2)
        y += 16
    else:
        # logo block
        if rng.random() < 0.6:
            lb = (M, y, M + 90, y + 90)
            if rng.random() < 0.5:
                c.d.ellipse(lb, fill=accent)
            else:
                c.rect(lb, fill=accent)
            ini = "".join(w[0] for w in vendor["name"].split()[:2]).upper()
            c.d.text((M + 45, y + 45), ini, font=B(14), fill=(255, 255, 255), anchor="mm")
            x0 = M + 110
        else:
            x0 = M
        c.text(x0, y, vendor["name"], B(fit(x0, vsize - 4, B(14))), "VENDOR", fill=accent)
        yy = y + base + vsize + 4
        inst = c.new_inst()
        for ln in wrap(c, vendor["address"], F(-3), 560):
            c.text(x0, yy, ln, F(-3), "VENDOR_ADDR", inst=inst)
            yy += base + 4
        c.text(x0, yy, f"Tel: {vendor['phone']}", F(-3))
        c.text(W - M, y, title, B(14), align="r", fill=accent)
        y = max(yy + base + 20, y + 130)

    # ---- tax ids
    if rng.random() < 0.85:
        k = rng.choice(["NTN", "NTN No", "NTN #", "N.T.N"])
        labelled(c, M, y, k, vendor["ntn"], B(-3), F(-3), "VENDOR_NTN", rng)
        if rng.random() < 0.6:
            labelled(c, M + 380, y, rng.choice(["STRN", "S.T.R.N", "GST No"]), vendor["strn"], B(-3), F(-3), "O", rng)
        y += base + 18

    # ---- meta block + bill to
    meta_right = rng.random() < 0.7
    k_no = rng.choice(["Invoice No", "Invoice #", "Inv No.", "Bill No", "Invoice Number", "Ref No", "Serial No"])
    k_date = rng.choice(["Date", "Invoice Date", "Dated", "Issue Date", "Bill Date"])
    k_due = rng.choice(["Due Date", "Payment Due", "Due On", "Pay By"])
    k_to = rng.choice(["Bill To", "Billed To", "Customer", "M/s", "Invoice To", "Sold To", "Buyer"])
    rows = [(k_no, inv_no, "INV_NO"), (k_date, fmt_date(rng, d, dfmt), "DATE")]
    if due:
        rows.append((k_due, fmt_date(rng, due, dfmt), "DUE_DATE"))
    if rng.random() < 0.4:
        rows.append((rng.choice(["P.O. No", "PO #", "DC No"]), str(rng.randint(100, 9999)), "O"))
    rng.shuffle(rows) if rng.random() < 0.2 else None
    boxed = rng.random() < 0.4
    if meta_right:
        mx, mw = W - M - 430, 430
        if boxed:
            c.rect((mx - 14, y - 10, W - M, y + len(rows) * (base + 16) + 6), outline=accent, width=2)
        yy = y
        for k, v, lab in rows:
            c.text(mx, yy, k + ":", B(-2))
            c.text(W - M - 12, yy, v, F(-2), lab, align="r")
            yy += base + 16
        # bill to on left
        c.text(M, y, k_to + ("" if k_to == "M/s" else ":"), B(-1))
        c.text(M, y + base + 10, customer, F(0), "CUSTOMER")
        if rng.random() < 0.7:
            for i, ln in enumerate(wrap(c, address(rng), F(-3), 520)[:2]):
                c.text(M, y + 2 * base + 22 + i * (base + 4), ln, F(-3))
        y = max(yy, y + 3 * base + 50) + 24
    else:
        for k, v, lab in rows:
            labelled(c, M, y, k, v, B(-2), F(-2), lab, rng)
            y += base + 14
        y += 10
        labelled(c, M, y, k_to, customer, B(-1), F(0), "CUSTOMER", rng)
        y += base + 30

    # ---- table
    cols_style = rng.choice(["sno", "plain", "unit"])
    heads = {"sno": ["S#", "Description", "Qty", "Rate", "Amount"],
             "plain": ["Item", "Qty", "Unit Price", "Total"],
             "unit": ["Sr.", "Particulars", "Quantity", "Price", "Amount (Rs)"]}[cols_style]
    if cols_style == "plain":
        xs = [M + 10, W - M - 470, W - M - 260, W - M - 10]
        aligns = ["l", "r", "r", "r"]
        keys = ["desc", "qty", "price", "amount"]
    else:
        xs = [M + 10, M + 80, W - M - 470, W - M - 260, W - M - 10]
        aligns = ["l", "l", "r", "r", "r"]
        keys = ["sno", "desc", "qty", "price", "amount"]
    lab_of = {"desc": "ITEM_DESC", "qty": "ITEM_QTY", "price": "ITEM_PRICE", "amount": "ITEM_AMT", "sno": "O"}
    tstyle = rng.choice(["grid", "header", "zebra", "lines"])
    th = base + 22
    hdr_fill = accent if tstyle in ("header", "zebra") else None
    if hdr_fill:
        c.rect((M, y, W - M, y + th), fill=hdr_fill)
    else:
        c.line(M, y, W - M, y, width=2)
    for x, h, a in zip(xs, heads, aligns):
        c.text(x, y + 10, h, B(-2), align=a, fill=(255, 255, 255) if hdr_fill else (20, 20, 20))
    y += th
    if not hdr_fill:
        c.line(M, y, W - M, y, width=2)
    rh = base + rng.randint(18, 30)
    for i, it in enumerate(items):
        if tstyle == "zebra" and i % 2 == 1:
            c.rect((M, y, W - M, y + rh), fill=(240, 240, 240))
        vals = {"sno": str(i + 1), "desc": it["desc"], "qty": f"{it['qty']:g}",
                "price": A(it["price"]), "amount": A(it["amount"])}
        for x, k, a in zip(xs, keys, aligns):
            c.text(x, y + (rh - base) / 2, vals[k], F(-2), lab_of[k], align=a)
        y += rh
        if tstyle in ("grid", "lines"):
            c.line(M, y, W - M, y, fill=(150, 150, 150))
    if tstyle == "grid":
        top = y - rh * len(items) - th
        for x in [M, *[xx - 14 for xx in xs[1:]], W - M]:
            c.line(x, top, x, y, fill=(150, 150, 150))
    c.line(M, y, W - M, y, width=2)
    y += 24

    # ---- totals
    lx, rx = W - M - 470, W - M - 10
    k_sub = rng.choice(["Sub Total", "Subtotal", "Gross Amount", "Total (excl. tax)", "Amount"])
    k_tax = rng.choice([f"GST @ {tax_rate}%", f"Sales Tax {tax_rate}%", f"S.Tax ({tax_rate}%)",
                        f"Tax {tax_rate}%", "GST", f"Sales Tax @{tax_rate}%"])
    k_disc = rng.choice(["Discount", "Less: Discount", "Disc."])
    k_tot = rng.choice(["Grand Total", "Total", "Net Payable", "Total Amount", "Amount Due",
                        "Balance Due", "Net Amount", "Total Payable", "TOTAL"])
    trows = []
    if tax_rate or discount or rng.random() < 0.5:
        trows.append((k_sub, A(subtotal), "SUBTOTAL"))
    if discount:
        trows.append((k_disc, A(discount), "DISCOUNT"))
    if tax_rate:
        trows.append((k_tax, A(tax), "TAX"))
    for k, v, lab in trows:
        c.text(lx, y, k, F(-2))
        c.text(rx, y, v, F(-2), lab, align="r")
        y += base + 14
    if rng.random() < 0.5:
        c.rect((lx - 14, y - 6, W - M, y + base + 18), fill=(235, 235, 235) if rng.random() < 0.6 else None,
               outline=accent, width=2)
    cur = rng.choice(["", "", "Rs. ", "PKR "])
    c.text(lx, y + 4, k_tot, B(0))
    totstr = cur + A(total)
    if cur:
        rr = c.text(rx, y + 4, A(total), B(0), "TOTAL", align="r")
        c.text(rx - c.width(A(total), B(0)) - 8, y + 4, cur.strip(), B(0), align="r")
    else:
        c.text(rx, y + 4, totstr, B(0), "TOTAL", align="r")
    y += base + 40
    if rng.random() < 0.35:  # hard negatives
        c.text(lx, y, rng.choice(["Amount Paid", "Advance", "Received"]), F(-2))
        c.text(rx, y, A(round(total * rng.choice([0, 0.3, 0.5]), 0)), F(-2), align="r")
        y += base + 14
        c.text(lx, y, rng.choice(["Previous Balance", "Opening Balance"]), F(-2))
        c.text(rx, y, A(rng.randint(0, 90) * 1000), F(-2), align="r")
        y += base + 20
    if rng.random() < 0.6:
        for ln in wrap(c, "Amount in words: " + amount_words(int(round(total))), F(-4), W - 2 * M):
            c.text(M, y, ln, F(-4))
            y += base + 2
        y += 16

    # ---- footer
    y = max(y + 30, H - rng.randint(260, 360))
    if rng.random() < 0.6:
        c.text(M, y, rng.choice(["Bank Details:", "Payment Details", "Please pay to:"]), B(-3))
        bank = rng.choice(["Meezan Bank", "HBL", "UBL", "MCB Bank", "Bank Alfalah", "Allied Bank", "Bank Al Habib"])
        c.text(M, y + base + 6, f"{bank}  A/C: {rng.randint(10**12, 10**13 - 1)}", F(-4))
        c.text(M, y + 2 * base + 12, f"IBAN: PK{rng.randint(10, 99)}{''.join(rng.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ') for _ in range(4))}{rng.randint(10**15, 10**16 - 1)}", F(-4))
    c.line(W - M - 300, y + 70, W - M, y + 70)
    c.text(W - M - 150, y + 80, rng.choice(["Authorized Signature", "For " + vendor["name"][:28], "Signature & Stamp"]), F(-4), align="c")
    c.text(W / 2, H - 70, rng.choice(["Thank you for your business!", "This is a computer generated invoice.",
                                      "E.&O.E.", "Goods once sold will not be taken back."]), F(-4), align="c")
    if rng.random() < 0.35:  # rubber stamp
        sx, sy = W - M - rng.randint(200, 300), y - rng.randint(0, 60)
        col = rng.choice([(40, 60, 170), (150, 30, 50)])
        c.d.ellipse((sx, sy, sx + 170, sy + 110), outline=col, width=4)
        c.d.text((sx + 85, sy + 55), "PAID" if rng.random() < 0.5 else "RECEIVED", font=B(4), fill=col, anchor="mm")

    gt = {"doc_type": "invoice", "vendor": vendor["name"], "vendor_ntn": vendor["ntn"],
          "vendor_addr": vendor["address"], "inv_no": inv_no, "date": d.isoformat(),
          "due_date": due.isoformat() if due else None, "customer": customer,
          "subtotal": subtotal, "tax": tax if tax_rate else 0.0, "tax_rate": tax_rate,
          "discount": discount, "total": total, "items": items, "category": vendor["category"]}
    return c, gt


# --------------------------------------------------------------------------- receipt
def render_receipt(rng: random.Random, vendor=None, d: date | None = None, items=None):
    if vendor is None:
        vendor = {"name": f"{rng.choice(PREFIX)} {rng.choice(SHOP_TYPES)}", "category": "Groceries",
                  "ntn": ntn(rng), "strn": strn(rng), "address": address(rng), "phone": phone(rng)}
    d = d or date(2026, 1, 1) + timedelta(days=rng.randint(0, 270))
    n = rng.choice([1, 2, 3, 3, 4, 5, 6, 7, 8, 10, 12])
    if items is None:
        items = []
        for name, lo, hi in rng.sample(SHOP_ITEMS, n):
            p = round(rng.uniform(lo, hi), 0)
            q = rng.choice([1, 1, 1, 2, 2, 3, 4, 6])
            items.append({"desc": name, "qty": q, "price": float(p), "amount": float(p * q)})
    subtotal = sum(i["amount"] for i in items)
    tax_rate = rng.choice([18, 18, 17, 0, 0])
    gst_incl = rng.random() < 0.5
    tax = round(subtotal * tax_rate / (100 + tax_rate), 2) if gst_incl else round(subtotal * tax_rate / 100, 2)
    discount = round(subtotal * 0.05, 0) if rng.random() < 0.15 else 0.0
    total = subtotal - discount + (0 if gst_incl else tax)
    fbr_fee = rng.random() < 0.3
    if fbr_fee:
        total += 1
    inv_no = rng.choice([f"{rng.randint(100000, 999999)}{d.strftime('%d%m%y')}{rng.randint(100, 999)}",
                         str(rng.randint(10000, 999999)), f"R-{rng.randint(1000, 99999)}"])

    W = rng.choice([560, 600, 640])
    H = 3000
    c = Canvas(W, H, bg=(255, 255, 255) if rng.random() < 0.5 else (248, 247, 242))
    fn, fb = pick_font(rng, MONO), pick_font(rng, MONO_BOLD)
    if rng.random() < 0.3:
        fn, fb = pick_font(rng, SANS), pick_font(rng, SANS_BOLD)
    base = rng.randint(18, 22)
    F = lambda s=0: font(fn, base + s)
    B = lambda s=0: font(fb, base + s)
    M = 24
    A = lambda x: f"{x:,.2f}" if rng.random() < 0.0 else (f"{x:,.2f}" if amt2 else f"{x:,.0f}")
    amt2 = rng.random() < 0.6
    y = 30
    c.text(W / 2, y, vendor["name"].upper() if rng.random() < 0.6 else vendor["name"], B(8), "VENDOR", align="c")
    y += base + 20
    inst = c.new_inst()
    for ln in wrap(c, vendor["address"], F(-2), W - 2 * M):
        c.text(W / 2, y, ln, F(-2), "VENDOR_ADDR", align="c", inst=inst)
        y += base + 4
    c.text(W / 2, y, f"Ph: {vendor['phone']}", F(-2), align="c")
    y += base + 8
    if rng.random() < 0.7:
        xr = c.text(M, y, "NTN:", F(-2))
        c.text(xr + 10, y, vendor["ntn"], F(-2), "VENDOR_NTN")
        y += base + 8
    dash = "-" * 60
    c.text(M, y, dash, F(-2)); y += base + 6
    c.text(W / 2, y, rng.choice(["SALES RECEIPT", "CASH RECEIPT", "SALE INVOICE", "RECEIPT"]), B(0), align="c")
    y += base + 12
    k = rng.choice(["FBR Invoice #", "Receipt #", "Bill No:", "Inv#", "Invoice No:"])
    xr = c.text(M, y, k, F(-2))
    c.text(xr + 10, y, inv_no, F(-2), "INV_NO")
    y += base + 6
    xr = c.text(M, y, rng.choice(["Date:", "Dt:", "Date"]), F(-2))
    xr = c.text(xr + 10, y, fmt_date(rng, d, rng.choice(["%d-%m-%Y", "%d/%m/%Y", "%d-%b-%Y", "%Y-%m-%d", "%d/%m/%y"])), F(-2), "DATE")
    c.text(W - M, y, f"{rng.randint(9, 22):02d}:{rng.randint(0, 59):02d}{rng.choice(['', ':' + str(rng.randint(10, 59))])}", F(-2), align="r")
    y += base + 6
    if rng.random() < 0.6:
        c.text(M, y, f"Cashier: {rng.choice(FIRST)}", F(-2))
        c.text(W - M, y, f"POS {rng.randint(1, 9)}", F(-2), align="r")
        y += base + 6
    c.text(M, y, dash, F(-2)); y += base + 6
    c.text(M, y, "Item", B(-2)); c.text(W - M - 190, y, "Qty", B(-2), align="r")
    c.text(W - M, y, "Amount", B(-2), align="r"); y += base + 6
    c.text(M, y, dash, F(-2)); y += base + 6
    two_line = rng.random() < 0.5
    for it in items:
        if two_line:
            c.text(M, y, it["desc"], F(-2), "ITEM_DESC"); y += base + 4
            xr = c.text(M + 30, y, f"{it['qty']:g}", F(-2), "ITEM_QTY")
            xr = c.text(xr + 8, y, "x", F(-2))
            c.text(xr + 8, y, A(it["price"]), F(-2), "ITEM_PRICE")
            c.text(W - M, y, A(it["amount"]), F(-2), "ITEM_AMT", align="r")
        else:
            desc = it["desc"]
            while c.width(desc, F(-2)) > W - M - 260 - M and len(desc) > 6:
                desc = desc[:-1]
            c.text(M, y, desc, F(-2), "ITEM_DESC")
            c.text(W - M - 190, y, f"{it['qty']:g}", F(-2), "ITEM_QTY", align="r")
            c.text(W - M, y, A(it["amount"]), F(-2), "ITEM_AMT", align="r")
        y += base + 8
    c.text(M, y, dash, F(-2)); y += base + 6

    def row(k, v, lab="O", bold=False):
        nonlocal y
        f = B(2) if bold else F(-2)
        c.text(M, y, k, f)
        c.text(W - M, y, v, f, lab, align="r")
        y += base + (12 if bold else 6)

    row(rng.choice(["Sub Total", "Gross", "Total Items Amt"]), A(subtotal), "SUBTOTAL")
    if discount:
        row("Discount", A(discount), "DISCOUNT")
    if tax_rate:
        row(f"GST {tax_rate}%{' (incl.)' if gst_incl else ''}", A(tax), "TAX")
    if fbr_fee:
        row("FBR POS Fee", A(1))
    row(rng.choice(["TOTAL", "Net Total", "Grand Total", "Total Rs", "Payable"]), A(total), "TOTAL", bold=True)
    cash = math.ceil(total / rng.choice([100, 500, 1000])) * rng.choice([100, 500, 1000]) if rng.random() < 0.7 else total
    cash = max(cash, total)
    row(rng.choice(["Cash", "Cash Received", "Tendered"]), A(cash))
    row(rng.choice(["Change", "Balance", "Return"]), A(cash - total))
    c.text(M, y, dash, F(-2)); y += base + 10
    if rng.random() < 0.6:  # FBR QR block
        q = 120
        qx = W / 2 - q / 2
        for i in range(12):
            for j in range(12):
                if rng.random() < 0.5 or (i < 3 and j < 3) or (i > 8 and j < 3) or (i < 3 and j > 8):
                    c.rect((qx + i * 10, y + j * 10, qx + i * 10 + 9, y + j * 10 + 9), fill=(10, 10, 10))
        y += q + 14
        c.text(W / 2, y, "Verify this invoice through FBR TaxAsaan", F(-5), align="c"); y += base + 4
    c.text(W / 2, y, rng.choice(["Thank you for shopping!", "No return without receipt", "Please visit again"]), F(-3), align="c")
    y += base + 40
    c.img = c.img.crop((0, 0, W, y))
    c.h = y
    gt = {"doc_type": "receipt", "vendor": vendor["name"], "vendor_ntn": vendor["ntn"],
          "vendor_addr": vendor["address"], "inv_no": inv_no, "date": d.isoformat(), "due_date": None,
          "customer": None, "subtotal": subtotal, "tax": tax if tax_rate else 0.0, "tax_rate": tax_rate,
          "discount": discount, "total": total, "items": items, "category": vendor.get("category", "Groceries")}
    return c, gt


# --------------------------------------------------------------------------- utility bill
def render_bill(rng: random.Random, util=None, d: date | None = None, customer=None, total=None):
    util = util or rng.choice(UTILITIES)
    uname, kind = util
    d = d or date(2026, 1, 1) + timedelta(days=rng.randint(0, 270))
    due = d + timedelta(days=rng.choice([7, 10, 12, 14]))
    customer = customer or (person(rng) if rng.random() < 0.4 else rng.choice(CLIENT_CO))
    ref = f"{rng.randint(10, 99)} {rng.randint(10000, 99999)} {rng.randint(1000000, 9999999)} {rng.choice('URC')}"
    units = rng.randint(80, 9000) if kind == "electric" else rng.randint(10, 900)
    if total is None:
        rate = {"electric": rng.uniform(45, 70), "gas": rng.uniform(120, 300), "water": rng.uniform(15, 40),
                "internet": 0}[kind]
        energy = units * rate if kind != "internet" else rng.choice([3500, 4999, 6500, 9999, 15000])
    else:
        energy = total / 1.25
    taxes = round(energy * rng.uniform(0.17, 0.32), 0)
    total = round(energy + taxes, 0)
    late = round(total * 1.1, 0)
    W, H = 1240, 1240
    c = Canvas(W, H)
    fn, fb = pick_font(rng, SANS), pick_font(rng, SANS_BOLD)
    base = rng.randint(19, 22)
    F = lambda s=0: font(fn, base + s)
    B = lambda s=0: font(fb, base + s)
    accent = rng.choice([(10, 80, 150), (0, 110, 80), (150, 60, 0), (90, 20, 120)])
    M = 60
    y = 50
    c.rect((0, 20, W, 140), fill=accent)
    c.text(M, 50, uname, B(12), "VENDOR", fill=(255, 255, 255))
    c.text(W - M, 60, {"electric": "ELECTRICITY BILL", "gas": "GAS BILL", "water": "WATER BILL",
                       "internet": "MONTHLY STATEMENT"}[kind], B(2), align="r", fill=(255, 255, 255))
    y = 170
    a = address(rng)
    c.text(M, y, a, F(-3), "VENDOR_ADDR")
    c.text(W - M, y, f"Helpline: {rng.choice(['118', '1199', '0800-' + str(rng.randint(10000, 99999))])}", F(-3), align="r")
    y += 50
    cells = [("Reference No", ref, "INV_NO"), ("Billing Month", d.strftime("%b-%y").upper(), "O"),
             ("Issue Date", fmt_date(rng, d, "%d-%b-%y" if rng.random() < 0.5 else "%d/%m/%Y"), "DATE"),
             ("Due Date", fmt_date(rng, due, "%d-%b-%y" if rng.random() < 0.5 else "%d/%m/%Y"), "DUE_DATE")]
    if rng.random() < 0.3:
        rng.shuffle(cells)
    cw = (W - 2 * M) / 4
    for i, (k, v, lab) in enumerate(cells):
        x = M + i * cw
        c.rect((x, y, x + cw, y + 90), outline=accent, width=2)
        c.rect((x, y, x + cw, y + 34), fill=(230, 236, 245))
        c.text(x + cw / 2, y + 6, k, B(-4), align="c")
        c.text(x + cw / 2, y + 48, v, F(-2), lab, align="c")
    y += 130
    labelled(c, M, y, rng.choice(["Name", "Consumer Name", "Customer"]), customer, B(-2), F(-1), "CUSTOMER", rng, sep=":")
    y += base + 14
    c.text(M, y, f"Address: {address(rng)}", F(-3)); y += base + 30
    rows = []
    if kind != "internet":
        rows += [("Units Consumed", f"{units:,}"), ("Previous Reading", str(rng.randint(10000, 90000))),
                 ("Present Reading", str(rng.randint(10000, 90000)))]
    rows += [("Energy / Service Charges", f"{energy:,.0f}"), ("GST", f"{taxes * 0.6:,.0f}"),
             ("Other Taxes & Duties", f"{taxes * 0.4:,.0f}")]
    if rng.random() < 0.3:
        rows.append(("Arrears", f"{rng.randint(1, 30) * 500:,}"))
    for k, v in rows:
        c.text(M, y, k, F(-2)); c.text(M + 560, y, v, F(-2), align="r")
        c.line(M, y + base + 8, M + 580, y + base + 8, fill=(200, 200, 200))
        y += base + 18
    bx = W - M - 460
    by = y - len(rows) * (base + 18)
    c.rect((bx, by, W - M, by + 220), outline=accent, width=3)
    c.text(bx + 20, by + 20, rng.choice(["PAYABLE WITHIN DUE DATE", "Amount Payable", "Total Payable"]), B(-2))
    c.text(W - M - 20, by + 60, f"{total:,.0f}", B(14), "TOTAL", align="r")
    c.text(bx + 20, by + 130, "PAYABLE AFTER DUE DATE", B(-4))
    c.text(W - M - 20, by + 165, f"{late:,.0f}", F(2), align="r")
    y = max(y, by + 260) + 20
    c.line(M, y, W - M, y, fill=(120, 120, 120))
    c.text(W / 2, y + 20, "Pay via banks, JazzCash, Easypaisa or online banking using the reference number.", F(-5), align="c")
    c.img = c.img.crop((0, 0, W, y + 70))
    c.h = y + 70
    gt = {"doc_type": "bill", "vendor": uname, "vendor_ntn": None, "vendor_addr": a, "inv_no": ref,
          "date": d.isoformat(), "due_date": due.isoformat(), "customer": customer, "subtotal": None,
          "tax": taxes, "tax_rate": None, "discount": 0.0, "total": total, "items": [],
          "category": "Utilities"}
    return c, gt


# ------------------------------------------------------------------- real-world bill layouts
# Issuer names as printed on real Pakistani bills (layouts are drawn from scratch, numbers are random).
TELCOS = [("Pakistan Telecommunication Company Limited", "PTCL", "www.ptcl.com.pk"),
          ("Nayatel (Pvt) Ltd", "Nayatel", "www.nayatel.com"),
          ("Cybernet StormFiber", "StormFiber", "www.stormfiber.com"),
          ("Wateen Telecom Limited", "Wateen", "www.wateen.com"),
          ("Transworld Home", "TW1", "www.tw1.com.pk"),
          ("Zong 4G Postpaid", "ZONG", "www.zong.com.pk"),
          ("Jazz Postpaid", "JAZZ", "www.jazz.com.pk"),
          ("NetLink Broadband", "NetLink", "www.netlink.pk"),
          ("SkyWave Fibre", "SkyWave", "www.skywave.pk")]
DISCOS = [("LAHORE ELECTRIC SUPPLY COMPANY", "LESCO", "electric"),
          ("ISLAMABAD ELECTRIC SUPPLY COMPANY", "IESCO", "electric"),
          ("FAISALABAD ELECTRIC SUPPLY COMPANY", "FESCO", "electric"),
          ("GUJRANWALA ELECTRIC POWER COMPANY", "GEPCO", "electric"),
          ("MULTAN ELECTRIC POWER COMPANY", "MEPCO", "electric"),
          ("PESHAWAR ELECTRIC SUPPLY COMPANY", "PESCO", "electric"),
          ("K-ELECTRIC LIMITED", "K-Electric", "electric"),
          ("SUI NORTHERN GAS PIPELINES LIMITED", "SNGPL", "gas"),
          ("SUI SOUTHERN GAS COMPANY LIMITED", "SSGC", "gas"),
          ("WATER AND SANITATION AGENCY", "WASA", "water")]


def _money(x, rs=True):
    return (f"Rs. {x:,.2f}" if rs else f"{x:,.2f}")


def render_bill_telecom(rng: random.Random, d: date | None = None, customer=None, issuer=None, pkg=None):
    """Telco / ISP invoice: legal name + logo word, big INVOICE, key-value panel, services and
    a bill summary with FED / withholding tax, payment slip repeating the key fields."""
    legal, short, web = issuer or rng.choice(TELCOS)
    d = d or date(2026, 1, 1) + timedelta(days=rng.randint(0, 270))
    due = d + timedelta(days=rng.choice([14, 15, 20, 21]))
    customer = customer or person(rng).upper()
    pkg = pkg or rng.choice([1999, 2499, 3499, 4199, 4911, 5999, 6999, 8999, 12999])
    tv = rng.choice([0, 0, 540, 699])
    extra = rng.choice([0, 0, 0, 500, 250])
    disc = rng.choice([0, 0, tv, 200]) if tv else rng.choice([0, 0, 200])
    service = pkg + tv + extra
    charges = service - disc
    fed = round(charges * rng.choice([0.17, 0.195]), 2)
    wht = round(charges * rng.choice([0.08, 0.10, 0.12, 0.15]), 2) if rng.random() < 0.7 else 0.0
    arrears = round(rng.choice([0, 0, 0, rng.uniform(1, 30)]), 2)
    credit = round(rng.choice([0, 0, rng.uniform(1, 10)]), 2)
    total = round(charges + fed + wht + arrears - credit, 0)
    late = round(total + rng.choice([200, 250, 330, total * 0.05]), 0)
    inv_no = str(rng.randint(10 ** 14, 10 ** 15 - 1)) if rng.random() < 0.6 else f"{rng.randint(10 ** 9, 10 ** 10 - 1)}"
    acct = str(rng.randint(10 ** 11, 10 ** 12 - 1))
    ntn_v, strn_v = ntn(rng), str(rng.randint(10 ** 11, 10 ** 13 - 1))
    phone_no = f"0{rng.choice([21, 42, 51, 41, 61, 91])}-{rng.randint(2000000, 9999999)}"

    W = 1240
    c = Canvas(W, 1754)
    fn, fb = pick_font(rng, SANS), pick_font(rng, SANS_BOLD)
    base = rng.randint(18, 21)
    F = lambda s=0: font(fn, base + s)
    B = lambda s=0: font(fb, base + s)
    accent = rng.choice([(90, 20, 110), (0, 90, 160), (200, 30, 40), (0, 120, 90), (40, 40, 40)])
    tint = tuple(int(255 - (255 - v) * 0.12) for v in accent)
    M = 70
    y = 30
    c.rect((M, 10, M + 520, 18), fill=accent)
    c.text(M, y + 10, short, B(26), fill=accent)
    lx = M + c.width(short, B(26)) + 40
    c.line(lx - 18, y, lx - 18, y + 110, fill=(150, 150, 150), width=2)
    inst = c.new_inst()
    yy = y
    for ln in wrap(c, legal, B(1), 300):
        c.text(lx, yy, ln, B(1), "VENDOR", inst=inst)
        yy += base + 8
    k1 = rng.choice([f"{short} STN:", "STRN:", "Sales Tax No:"])
    c.text(lx, yy + 8, k1, B(-3)); c.text(lx + 150, yy + 8, strn_v, F(-3))
    k2 = rng.choice([f"{short} NTN:", "NTN:", "NTN No:"])
    c.text(lx, yy + 8 + base + 6, k2, B(-3)); c.text(lx + 150, yy + 8 + base + 6, ntn_v, F(-3), "VENDOR_NTN")
    c.text(M, y + 130, web, B(-1))
    c.text(W - M - 230, y + 10, rng.choice(["INVOICE", "BILL", "TAX INVOICE", "STATEMENT"]), B(22), align="c")
    c.rect((W - M - 440, y + 70, W - M, y + 140), outline=accent, width=3)
    c.text(W - M - 220, y + 84, phone_no, B(18), align="c")
    yy = y + 160
    labelled(c, W - M - 440, yy, "Invoice #", inv_no, F(-2), F(-2), "INV_NO", rng, gap=60, sep="")
    yy += base + 6
    labelled(c, W - M - 440, yy, rng.choice(["Issue Date:", "Bill Date:", "Invoice Date:"]), fmt_date(rng, d, "%d-%m-%Y"),
             F(-2), F(-2), "DATE", rng, gap=24, sep="")
    yy += base + 14
    panel = [("Account ID", acct, "O"), ("Billing Month", d.strftime("%b-%Y"), "O"),
             ("Amount Due", _money(total), "TOTAL"), ("Due Date", fmt_date(rng, due, "%d-%m-%Y"), "DUE_DATE"),
             ("Amount After Due Date", _money(late), "O")]
    for k, v, lab in panel:
        c.rect((W - M - 440, yy, W - M - 210, yy + base + 12), fill=accent)
        c.text(W - M - 430, yy + 4, k, F(-1), fill=(255, 255, 255))
        c.rect((W - M - 206, yy, W - M, yy + base + 12), fill=tint)
        c.text(W - M - 198, yy + 4, v, B(-1) if lab != "O" else F(-1), lab)
        yy += base + 16
    # customer box
    c.rect((M, y + 180, W - M - 470, y + 380), outline=accent, width=2)
    c.text(M + 24, y + 200, customer, B(-2), "CUSTOMER")
    cy = y + 240
    for ln in wrap(c, address(rng).upper(), F(-3), W - 2 * M - 540):
        c.text(M + 24, cy, ln, F(-3)); cy += base + 4
    y = max(yy, y + 400) + 10
    c.text(M + 20, y, f"Customer NTN/STN/CNIC: {rng.randint(10 ** 12, 10 ** 13 - 1)}", F(-3))
    y += base + 22
    # services + bill summary
    c.rect((M, y, M + 640, y + 40), fill=accent)
    c.text(M + 12, y + 6, "SERVICES DETAIL", B(2), fill=(255, 255, 255))
    sx = W - M - 380
    c.rect((sx, y, W - M, y + 40), fill=accent)
    c.text(sx + 12, y + 6, "BILL SUMMARY", B(2), fill=(255, 255, 255))
    y0 = y + 54
    c.text(M, y0, rng.choice(["Broadband", "Internet", "Bundle", "Fiber"]) + f" {rng.choice([20, 30, 50, 75, 100])} Mbps", F(-1))
    c.text(M + 640, y0, _money(pkg), F(-1), align="r")
    if tv:
        c.text(M, y0 + base + 12, "TV / IPTV", F(-1)); c.text(M + 640, y0 + base + 12, _money(tv), F(-1), align="r")
    rows = [("Line Rent / Bundle", _money(pkg), "O"), ("TV", _money(tv), "O"), ("Extra Usage", _money(extra), "O"),
            ("Discount", _money(disc), "DISCOUNT" if disc else "O"), ("Total Service Charges", _money(charges), "SUBTOTAL"),
            ("Arrears", _money(arrears), "O"), ("Credit", _money(credit), "O"),
            (rng.choice(["FED/Sales Tax", "Sales Tax", "GST/FED"]), _money(fed), "TAX"),
            ("W.H. Tax", _money(wht), "O"), ("Late Pay Surcharge", _money(0), "O")]
    ry = y0
    for k, v, lab in rows:
        c.text(sx, ry, k, F(-1) if lab != "SUBTOTAL" else B(-1))
        c.text(W - M, ry, v, F(-1) if lab != "SUBTOTAL" else B(-1), lab, align="r")
        ry += base + 14
    c.line(sx, ry, W - M, ry, fill=(30, 30, 30), width=2)
    ry += 8
    c.text(sx, ry, rng.choice(["Grand Total", "Total Payable", "Total Amount Due"]), B(0))
    c.text(W - M, ry, _money(total), B(0), "TOTAL", align="r")
    y = ry + base + 50
    c.rect((M, y, W - M, y + 70), fill=(242, 242, 242))
    c.text(W / 2, y + 20, rng.choice(["For easy bill payments download our app today.",
                                      "Pay via bank, ATM, JazzCash, Easypaisa or our app.",
                                      "Upgrade your speed - call our helpline."]), B(-2), align="c")
    y += 110
    if rng.random() < 0.6:  # promo banner block (real bills carry adverts)
        c.rect((M, y, W - M, y + 260), fill=tuple(rng.randint(30, 200) for _ in range(3)))
        c.text(M + 40, y + 60, rng.choice(["AZAADI OFFER", "SPEED BOOST", "NEW PACKAGES", "FREE UPGRADE"]), B(30), fill=(255, 255, 255))
        c.text(M + 40, y + 150, f"Rs. {rng.choice([999, 1099, 2499, 4999])}/- per month", B(6), fill=(255, 255, 255))
        y += 290
    # payment slip
    c.line(M, y, W - M, y, fill=(120, 120, 120), width=2)
    y += 20
    c.rect((M, y, M + 360, y + 44), fill=accent)
    c.text(M + 14, y + 8, "FOR PAYMENT USE", B(2), fill=(255, 255, 255))
    px = M + 520
    for k, v, lab in [("Invoice #", inv_no, "O"), ("Billing Month:", d.strftime("%b-%Y"), "O"),
                      ("Due Date:", fmt_date(rng, due, "%d-%m-%Y"), "O"), ("Total Amount Due:", _money(total), "O"),
                      ("Payable After Due Date:", _money(late), "O")]:
        c.text(px, y, k, B(-3)); c.text(W - M - 240, y, v, F(-3), align="r")
        y += base + 4
    c.text(M, y - 60, f"Account ID: {acct}", F(-3))
    c.text(M, y - 30, f"Phone No: {phone_no}", F(-3))
    c.img = c.img.crop((0, 0, W, y + 50))
    c.h = y + 50
    gt = {"doc_type": "bill", "vendor": legal, "vendor_ntn": ntn_v, "vendor_addr": None, "inv_no": inv_no,
          "date": d.isoformat(), "due_date": due.isoformat(), "customer": customer, "subtotal": charges,
          "tax": fed, "tax_rate": None, "discount": float(disc), "total": total, "items": [], "category": "Utilities"}
    return c, gt


def render_bill_disco(rng: random.Random, d: date | None = None, customer=None, issuer=None, scale=1.0):
    """Electricity / gas / water bill in the dense grid style of DISCO, SNGPL and SSGC bills."""
    legal, short, kind = issuer or rng.choice(DISCOS)
    d = d or date(2026, 1, 1) + timedelta(days=rng.randint(0, 270))
    reading = d - timedelta(days=rng.randint(2, 6))
    due = d + timedelta(days=rng.choice([7, 10, 12, 14]))
    customer = customer or person(rng).upper()
    units = int((rng.randint(60, 1200) if kind == "electric" else rng.randint(5, 300)) * scale)
    rate = {"electric": rng.uniform(38, 62), "gas": rng.uniform(150, 450), "water": rng.uniform(20, 60)}[kind]
    cost = round(units * rate, 0)
    fc = round(units * rng.uniform(2, 8), 0) if kind == "electric" else 0
    duty = round(cost * 0.015, 0) if kind == "electric" else 0
    tvfee = 35 if kind == "electric" else 0
    gst = round((cost + fc) * 0.18, 0)
    it = round((cost + fc) * rng.choice([0, 0, 0.075]), 0)
    meter_rent = rng.choice([0, 25, 40])
    total = cost + fc + duty + tvfee + gst + it + meter_rent
    late = round(total * 1.1, 0)
    ref = f"{rng.randint(10, 99)} {rng.randint(10000, 99999)} {rng.randint(1000000, 9999999)}" + (f" {rng.choice('URC')}" if kind == "electric" else "")
    if kind == "gas":
        ref = f"{rng.randint(10 ** 10, 10 ** 11 - 1)}"
    W = 1240
    c = Canvas(W, 1754, bg=(255, 255, 255) if rng.random() < 0.5 else (250, 248, 240))
    fn, fb = pick_font(rng, SANS), pick_font(rng, SANS_BOLD)
    base = rng.randint(16, 19)
    F = lambda s=0: font(fn, base + s)
    B = lambda s=0: font(fb, base + s)
    ink = rng.choice([(0, 0, 0), (20, 40, 110), (0, 90, 60), (140, 20, 20)])
    M = 50
    y = 30
    c.text(W / 2, y, legal, B(10), "VENDOR", align="c", fill=ink)
    y += base + 22
    c.text(W / 2, y, rng.choice(["ELECTRICITY CONSUMER BILL", "CONSUMER BILL", "GAS BILL", "WATER BILL"])
           if kind != "electric" else "ELECTRICITY CONSUMER BILL", B(2), align="c")
    y += base + 24
    grid = [("CONNECTION DATE", fmt_date(rng, d - timedelta(days=rng.randint(400, 6000)), "%d-%b-%y").upper(), "O"),
            ("CONNECTED LOAD", str(rng.randint(1, 15)), "O"),
            ("BILL MONTH", d.strftime("%b %y").upper(), "O"),
            ("READING DATE", fmt_date(rng, reading, "%d-%b-%y").upper(), "O"),
            ("ISSUE DATE", fmt_date(rng, d, "%d-%b-%y").upper(), "DATE"),
            ("DUE DATE", fmt_date(rng, due, "%d-%b-%y").upper(), "DUE_DATE")]
    cw = (W - 2 * M) / len(grid)
    for i, (k, v, lab) in enumerate(grid):
        x = M + i * cw
        c.rect((x, y, x + cw, y + 74), outline=ink, width=1)
        c.text(x + cw / 2, y + 8, k, B(-6), align="c")
        c.text(x + cw / 2, y + 40, v, F(-2), lab, align="c")
    y += 90
    grid2 = [("REFERENCE NO", ref, "INV_NO"), ("CONSUMER ID", str(rng.randint(10 ** 6, 10 ** 8)), "O"),
             ("TARIFF", rng.choice(["A-1(01)T", "A-1a(01)", "B-1", "Domestic"]), "O"), ("METER NO", str(rng.randint(10 ** 6, 10 ** 9)), "O")]
    cw = (W - 2 * M) / len(grid2)
    for i, (k, v, lab) in enumerate(grid2):
        x = M + i * cw
        c.rect((x, y, x + cw, y + 74), outline=ink, width=1)
        c.text(x + cw / 2, y + 8, k, B(-6), align="c")
        c.text(x + cw / 2, y + 40, v, F(-2), lab, align="c")
    y += 92
    c.text(M, y, "NAME & ADDRESS", B(-4)); y += base + 6
    c.text(M, y, customer, B(-1), "CUSTOMER"); y += base + 8
    for ln in wrap(c, address(rng).upper(), F(-3), 560):
        c.text(M, y, ln, F(-3)); y += base + 4
    y += 10
    # readings
    prev_r = rng.randint(1000, 90000)
    hy = y + 140  # consumption history goes under the readings box
    c.rect((M, y, M + 560, y + 120), outline=ink)
    for i, (k, v) in enumerate([("PRESENT", prev_r + units), ("PREVIOUS", prev_r), ("UNITS", units)]):
        c.text(M + 20 + i * 180, y + 14, k, B(-5)); c.text(M + 20 + i * 180, y + 60, f"{v:,}", F(0))
    # charges on the right
    rows = [("COST OF ELECTRICITY" if kind == "electric" else "GAS CHARGES" if kind == "gas" else "WATER CHARGES", cost),
            ("FUEL PRICE ADJUSTMENT", fc), ("ELECTRICITY DUTY", duty), ("TV FEE", tvfee), ("METER RENT", meter_rent),
            ("GST", gst), ("INCOME TAX", it)]
    rows = [r for r in rows if r[1] or (kind == "electric" and rng.random() < 0.3)]
    rx = W - M - 520
    ry = y
    for k, v in rows:
        c.text(rx, ry, k, F(-3)); c.text(W - M, ry, f"{v:,.0f}", F(-3), "TAX" if k == "GST" else "O", align="r")
        c.line(rx, ry + base + 4, W - M, ry + base + 4, fill=(190, 190, 190))
        ry += base + 12
    y = max(y + 140, ry + 10, hy + 7 * (base + 4) - base * 3 - 50 + 20)
    c.rect((rx, y, W - M, y + base * 3 + 40), outline=ink, width=3)
    c.text(rx + 14, y + 10, rng.choice(["PAYABLE WITHIN DUE DATE", "AMOUNT PAYABLE", "TOTAL PAYABLE"]), B(-2))
    c.text(W - M - 14, y + 10 + base + 10, f"{total:,.0f}", B(8), "TOTAL", align="r")
    y += base * 3 + 50
    c.text(rx + 14, y, "L.P. SURCHARGE", F(-3)); c.text(W - M - 14, y, f"{late - total:,.0f}", F(-3), align="r")
    y += base + 10
    c.text(rx + 14, y, "PAYABLE AFTER DUE DATE", B(-3)); c.text(W - M - 14, y, f"{late:,.0f}", B(-3), align="r")
    y += base + 40
    # consumption history table on the left (dense numbers a real bill has)
    c.text(M, hy, "MONTH   UNITS   BILL   PAYMENT", B(-5))
    for i in range(6):
        mo = (d - timedelta(days=30 * (i + 1))).strftime("%b%y").upper()
        u = max(10, int(units * rng.uniform(0.5, 1.4)))
        c.text(M, hy + (i + 1) * (base + 4), f"{mo}   {u}   {int(u * rate * 1.3):,}   {int(u * rate * 1.3):,}", F(-5))
    c.line(M, y, W - M, y, fill=(120, 120, 120), width=2)
    y += 14
    c.text(M, y, f"{short} - BANK COPY", B(-3))
    c.text(M + 420, y, f"REF NO: {ref}", F(-3))
    c.text(W - M, y, f"DUE DATE: {fmt_date(rng, due, '%d-%b-%y').upper()}", F(-3), align="r")
    y += base + 8
    c.text(M, y, f"PAYABLE WITHIN DUE DATE: {total:,.0f}", F(-3))
    c.text(W - M, y, f"AFTER DUE DATE: {late:,.0f}", F(-3), align="r")
    y += base + 30
    c.img = c.img.crop((0, 0, W, y))
    c.h = y
    gt = {"doc_type": "bill", "vendor": legal, "vendor_ntn": None, "vendor_addr": None, "inv_no": ref,
          "date": d.isoformat(), "due_date": due.isoformat(), "customer": customer, "subtotal": None,
          "tax": float(gst), "tax_rate": None, "discount": 0.0, "total": float(total), "items": [], "category": "Utilities"}
    return c, gt


def render(rng: random.Random, kind=None, **kw):
    kind = kind or rng.choices(DOC_TYPES, weights=[0.46, 0.3, 0.24])[0]
    fn = {"invoice": render_invoice, "receipt": render_receipt, "bill": render_bill}[kind]
    if kind == "bill" and not kw and REAL_BILLS:
        fn = rng.choice([render_bill, render_bill_telecom, render_bill_disco])
    return fn(rng, **kw)


REAL_BILLS = True  # dataset builds mix in the real-world bill layouts; seed_demo passes its own utilities


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/synth")
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    for i in range(9):
        c, gt = render(rng, DOC_TYPES[i % 3])
        c.img.save(out / f"s{i}_{gt['doc_type']}.png")
        print(i, gt["doc_type"], gt["vendor"], gt["total"], len(c.words))
