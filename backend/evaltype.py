"""Doc-type confusion for one model on held-out sets: raw model vs final (after label reader).

  DM_MODELS=../models_v2 DM_DATA=../data/v2 ../.venv/bin/python evaltype.py synth_test.jsonl
"""
import collections
import json
import sys

import torch

import extract
import train
from model import Extractor

if __name__ == "__main__":
    torch.set_num_threads(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = Extractor().to(dev)
    m.load_state_dict(torch.load(train.MODELS / "extractor.pt", map_location=dev))
    m.eval()
    for name in sys.argv[1:]:
        raw, fin = collections.Counter(), collections.Counter()
        for d in train.load(name):
            ws = [dict(w) for w in d["words"]]
            if not ws:
                continue
            ids, pr, dt, dp = train.predict(m, ws, d["w"], d["h"], dev)
            rec = extract.build_record(ws, ids, pr, dt, dp)
            raw[(d["doc_type"], dt)] += 1
            fin[(d["doc_type"], rec["doc_type"])] += 1
        for lab, c in (("raw", raw), ("final", fin)):
            ok = sum(v for (a, b), v in c.items() if a == b)
            print(name, str(train.MODELS), lab, round(100 * ok / sum(c.values()), 2),
                  json.dumps({f"{a}->{b}": v for (a, b), v in sorted(c.items()) if a != b}), flush=True)
