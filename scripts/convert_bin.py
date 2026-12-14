"""Konverterar Kansallisarkistos multicentury-htr-model (pytorch_model.bin, pickle) till safetensors – en gång.

pytorch_model.bin läses med torch.load(weights_only=True): bara tensorer och enkla typer avpicklas,
ingen godtycklig kod kan köras. Filen har fel CRC i zip-katalogen men sha256 stämmer med källan
(scripts/download.py kontrollerar), och weights_only-läsningen fungerar ändå.
Tjänsten laddar sedan bara model.safetensors.

  source env.sh && python scripts/convert_bin.py [--model models/multicentury-htr-model] [--out FIL]
"""
import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "multicentury-htr-model"))
    ap.add_argument("--out", default=None, help="standard: <model>/model.safetensors")
    args = ap.parse_args()
    src = Path(args.model) / "pytorch_model.bin"
    dst = Path(args.out) if args.out else Path(args.model) / "model.safetensors"
    sd = torch.load(src, map_location="cpu", weights_only=True)
    if "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    # safetensors tillåter inte delat minne mellan tensorer (bundna vikter): spara egna kopior
    out = {k: v.detach().clone().contiguous() for k, v in sd.items() if isinstance(v, torch.Tensor)}
    save_file(out, str(dst), metadata={"format": "pt"})
    print(f"{len(out)} tensorer → {dst}")


if __name__ == "__main__":
    main()
