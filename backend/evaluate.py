"""Score the saved model on the held-out sets without training (GPU if present, 1 CPU thread).

  ../.venv/bin/python evaluate.py [synth_test.jsonl sroie_test.jsonl ...]
"""
import json
import sys

import torch

import train
from model import Extractor

if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = Extractor().to(dev)
    m.load_state_dict(torch.load(train.MODELS / "extractor.pt", map_location=dev))
    m.eval()
    for name in sys.argv[1:] or ["synth_test.jsonl", "sroie_test.jsonl"]:
        print(name, json.dumps(train.evaluate(m, train.load(name), dev, with_rules=False)), flush=True)
