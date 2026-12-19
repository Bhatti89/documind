import sys, torch, extract, train, keyvals
from model import Extractor
torch.set_num_threads(1)
dev = "cuda"
m = Extractor().to(dev); m.load_state_dict(torch.load(train.MODELS / "extractor.pt", map_location=dev)); m.eval()
for d in train.load("synth_test.jsonl"):
    ws = [dict(w) for w in d["words"]]
    ids, pr, dt, dp = train.predict(m, ws, d["w"], d["h"], dev)
    rec = extract.build_record(ws, ids, pr, dt, dp)
    if rec["doc_type"] != d["doc_type"]:
        t = " ".join(w["t"] for w in ws)
        print(d["doc_type"], "->", rec["doc_type"], round(dp, 2), d.get("layout") or d["gt"].get("layout"), d["gt"].get("vendor"), "|", t[:230].replace("\n", " "))
