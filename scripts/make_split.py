#!/usr/bin/env python
"""Delar målarkiven i träning / validering / buffert / test, i sammanhängande block.

Raderna ligger i läsordning, men sid-id saknas. Sammanhängande block plus en buffert
på 20 rader (som kastas) gör att samma sida i praktiken inte hamnar både i träning och
test. Deterministiskt – ingen slump – så att uppdelningen går att återskapa exakt.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from htr import RESULTS  # noqa: E402
from htr.data import load_lines  # noqa: E402

# Valda före utvärderingen utifrån modellkortets CER (svårast, med tillräckligt många rader)
TARGETS = ["1654_R0001308", "1871_K0017448", "1887-1892_A0002409"]
TRAIN_FRAC, VAL_FRAC, GAP = 0.45, 0.05, 20

split = {}
for name in TARGETS:
    lines = load_lines(name)
    n = len(lines)
    n_train, n_val = round(n * TRAIN_FRAC), max(8, round(n * VAL_FRAC))
    idx = list(range(n))
    split[name] = {
        "train": idx[:n_train],
        "val": idx[n_train:n_train + n_val],
        "gap": idx[n_train + n_val:n_train + n_val + GAP],
        "test": idx[n_train + n_val + GAP:],
    }
    train_txt = {lines[i]["text"].strip() for i in split[name]["train"]}
    dup = sum(lines[i]["text"].strip() in train_txt for i in split[name]["test"])
    print(name, {k: len(v) for k, v in split[name].items()}, "identiska rader train∩test:", dup)

out = RESULTS / "finetune_split.json"
out.write_text(json.dumps(split))
print("skrev", out)
