#!/usr/bin/env python3
"""Packar upp seg-datasetets tar.gz säkert (tarfile-filter 'data': inga absoluta
sökvägar, inga '..', inga symlänkar ut ur målmappen, inga körbara rättigheter)."""
import sys, tarfile
from pathlib import Path
src = Path(sys.argv[1]); dst = Path(sys.argv[2]); dst.mkdir(parents=True, exist_ok=True)
for tgz in sorted(src.rglob("*.tar.gz")):
    with tarfile.open(tgz) as t:
        t.extractall(dst, filter="data")
    print("uppackad", tgz.name)
