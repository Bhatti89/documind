"""Score model + label reader on held-out sets, with and without the label reader.

  ../.venv/bin/python evalfull.py synth_test.jsonl sroie_test.jsonl
"""
import json
import sys

import torch

import extract
import train
from model import Extractor

if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = Extractor().to(dev)
    m.load_state_dict(torch.load(train.MODELS / "extractor.pt", map_location=dev))
    m.eval()
    for name in sys.argv[1:]:
        docs = train.load(name)
        for flag in (False, True):
            extract.USE_LABELS = flag
            r = train.evaluate(m, docs, dev, with_rules=False)
            print(name, "labels" if flag else "model ", r["field_acc"], json.dumps(r["fields"]), "doc", r["doc_type_acc"], flush=True)
