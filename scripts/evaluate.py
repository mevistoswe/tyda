#!/usr/bin/env python
"""Utvärderar en TrOCR-modell med CER/WER på Riksarkivets out-of-domain-testdata.

Exempel:
  python scripts/evaluate.py --model models/trocr-base-handwritten-hist-swe-2 --tag swe2_greedy
  python scripts/evaluate.py --model ... --beams 4 --tag swe2_beam4
  python scripts/evaluate.py --model ... --split results/finetune_split.json --split-part test

Utdata i results/eval/<tag>/: predictions.jsonl (per rad) och summary.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from htr import RESULTS  # noqa: E402
from htr.data import archives, decode, load_lines  # noqa: E402
from htr.metrics import cer_wer  # noqa: E402
from htr.recognizer import DecodeSettings, LineRecognizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--beams", type=int, default=1)
    ap.add_argument("--no-repeat-ngram", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--no-bos-prefix", action="store_true", help="modellens ursprungliga avkodning")
    ap.add_argument("--archives", nargs="*", help="standard: alla 19")
    ap.add_argument("--limit", type=int, help="max rader per arkiv (för röktest)")
    ap.add_argument("--split", help="JSON med {arkiv: {part: [radindex]}}")
    ap.add_argument("--split-part", default="test")
    args = ap.parse_args()

    split = json.loads(Path(args.split).read_text()) if args.split else None
    names = args.archives or (sorted(split) if split else archives())
    rec = LineRecognizer(args.model)
    settings = DecodeSettings(num_beams=args.beams, no_repeat_ngram_size=args.no_repeat_ngram,
                              length_penalty=2.0 if args.beams > 1 else 1.0, batch_size=args.batch_size,
                              bos_prefix=not args.no_bos_prefix)
    out_dir = RESULTS / "eval" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    per_archive, all_refs, all_hyps = {}, [], []
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    with open(out_dir / "predictions.jsonl", "w") as f:
        for name in names:
            lines = load_lines(name)
            if split:
                keep = set(split[name][args.split_part])
                lines = [ln for ln in lines if ln["idx"] in keep]
            lines = lines[: args.limit] if args.limit else lines
            hyps = rec.recognize([decode(ln["image_bytes"]) for ln in lines], settings)
            refs = [ln["text"] for ln in lines]
            per_archive[name] = cer_wer(refs, hyps)
            all_refs += refs
            all_hyps += hyps
            for ln, h in zip(lines, hyps):
                f.write(json.dumps({"archive": name, "idx": ln["idx"], "ref": ln["text"], "hyp": h},
                                   ensure_ascii=False) + "\n")
            m = per_archive[name]
            print(f"{name:32} n={m['lines']:4}  CER={m['cer']:.4f}  WER={m['wer']:.4f}", flush=True)

    total = cer_wer(all_refs, all_hyps)
    # Makromedel: varje arkiv väger lika (mindre känsligt för att stora arkiv dominerar)
    macro_cer = sum(m["cer"] for m in per_archive.values()) / len(per_archive)
    macro_wer = sum(m["wer"] for m in per_archive.values()) / len(per_archive)
    summary = {
        "model": args.model, "tag": args.tag, "decode": vars(settings),
        "split": args.split and f"{args.split}:{args.split_part}",
        "total_micro": total, "macro_cer": macro_cer, "macro_wer": macro_wer,
        "per_archive": per_archive, "seconds": round(time.time() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"TOTALT (mikro) CER={total['cer']:.4f} WER={total['wer']:.4f} | makro CER={macro_cer:.4f} "
          f"WER={macro_wer:.4f} | {summary['seconds']} s | topp-VRAM {summary['peak_vram_gb']} GB")


if __name__ == "__main__":
    main()
