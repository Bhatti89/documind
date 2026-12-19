"""Pick which fields the printed-label reader may override, on held-out sets.

  ../.venv/bin/python evalpolicy.py synth_test.jsonl sroie_test.jsonl bills_test.jsonl
"""
import itertools
import json
import sys
from collections import defaultdict

import torch

import extract
import train
from model import Extractor

POLICIES = {
    "model only": None,
    "fill gaps": {},
    "+inv_no": {"inv_no": 2},
    "+inv_no,due": {"inv_no": 2, "due_date": 1},
    "+inv_no,due,date": {"inv_no": 2, "due_date": 1, "date": 1},
    "+inv_no,due,date,total": {"inv_no": 2, "due_date": 1, "date": 1, "total": 2},
    "+all": {"inv_no": 4, "due_date": 3, "date": 3, "total": 6, "tax": 4},
}

if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = Extractor().to(dev)
    m.load_state_dict(torch.load(train.MODELS / "extractor.pt", map_location=dev))
    m.eval()
    for name in sys.argv[1:]:
        docs = train.load(name)
        preds = []
        for d in docs:
            ws = [dict(w) for w in d["words"]]
            if ws:
                preds.append((d, ws, train.predict(m, ws, d["w"], d["h"], dev)))
        for pname, pol in POLICIES.items():
            extract.USE_LABELS = pol is not None
            extract.OVERRIDE = pol or {}
            per = defaultdict(list)
            for d, ws, (ids, pr, dt, dp) in preds:
                rec = extract.build_record([dict(w) for w in ws], ids, pr, dt, dp)
                for k, tv in train.gt_of(d).items():
                    r = train.same(k, rec["fields"].get(k, {}).get("value"), tv)
                    if r is not None:
                        per[k].append(r)
                per["doc_type"].append(rec["doc_type"] == d["doc_type"])
            allv = [x for k, v in per.items() if k != "doc_type" for x in v]
            print(f"{name:18s} {pname:26s} {100 * sum(allv) / len(allv):6.2f}",
                  " ".join(f"{k}={100 * sum(v) / len(v):.1f}" for k, v in per.items()), flush=True)
