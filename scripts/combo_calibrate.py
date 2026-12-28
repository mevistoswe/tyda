"""Kalibrerat radval mellan flera modeller (CPU, läser results/eval/combo/*.jsonl).

Modellernas säkerhetsvärden är inte jämförbara rakt av (TrOCR räknar per BPE-token, SATRN per
tecken, stora modeller är ofta självsäkrare). Därför översätts varje modells radsäkerhet till
förväntat teckenfel med en monoton kurva (binning på log(1-säkerhet)), anpassad på hälften av
arkiven och utvärderad på den andra hälften (2-faldig korsvalidering per arkiv – inget
läckage mellan anpassning och mätning). Per rad väljs läsningen med lägst förväntat fel.

  python scripts/combo_calibrate.py swe-2 multicentury satrn ...   (filnamn utan .jsonl)
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from htr.metrics import cer_wer, clean  # noqa: E402

COMBO = ROOT / "results" / "eval" / "combo"


def line_err(ref, hyp):
    m = cer_wer([ref], [hyp])
    return m["char_errors"], max(len(ref), 1)


def fit_curve(conf, err, n, bins=12):
    """Monoton kurva säkerhet → fel per tecken (kvantilbinning + kumulativt max baklänges)."""
    x = np.log(np.clip(1 - np.asarray(conf), 1e-6, 1))
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, bins - 1)
    rate = np.array([err[idx == b].sum() / max(n[idx == b].sum(), 1) for b in range(bins)])
    rate = np.maximum.accumulate(rate)          # större osäkerhet → aldrig lägre förväntat fel
    return edges, rate


def apply_curve(curve, conf):
    edges, rate = curve
    x = np.log(np.clip(1 - np.asarray(conf), 1e-6, 1))
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(rate) - 1)
    return rate[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--max-size", type=int, default=4)
    ap.add_argument("--save", action="store_true", help="spara kurvor till models/combine_calibration.json")
    args = ap.parse_args()
    data = [{(r["archive"], r["idx"]): r for r in map(json.loads, (COMBO / f"{m}.jsonl").open())}
            for m in args.models]
    keys = [k for k in data[0] if k[0] not in set(args.exclude) and all(k in d for d in data)]
    refs = [clean(data[0][k]["ref"]) for k in keys]
    arch = sorted({k[0] for k in keys})
    fold = {a: i % 2 for i, a in enumerate(arch)}
    f_of = np.array([fold[k[0]] for k in keys])
    hyps = [[clean(d[k]["text"]) for k in keys] for d in data]
    conf = [np.array([d[k]["confidence"] for k in keys]) for d in data]
    errs = [np.array([line_err(r, h)[0] for r, h in zip(refs, hm)], dtype=float) for hm in hyps]
    n = np.array([max(len(r), 1) for r in refs], dtype=float)

    # Förväntat fel per modell och rad, anpassat på andra foldens arkiv
    pred = [np.zeros(len(keys)) for _ in data]
    for m in range(len(data)):
        for f in (0, 1):
            tr, te = f_of != f, f_of == f
            pred[m][te] = apply_curve(fit_curve(conf[m][tr], errs[m][tr], n[tr]), conf[m][te])

    def cer_of(choice):   # choice: modellindex per rad
        e = sum(errs[c][i] for i, c in enumerate(choice))
        return e / n.sum()

    res = {"rader": len(keys), "ensam": {}, "kalibrerat radval": {}, "okalibrerat radval": {}}
    for m, name in enumerate(args.models):
        res["ensam"][name] = round(cer_of([m] * len(keys)), 4)
    for size in range(2, min(args.max_size, len(data)) + 1):
        for combo in itertools.combinations(range(len(data)), size):
            label = " + ".join(args.models[i] for i in combo)
            ch = [combo[int(np.argmin([pred[c][i] for c in combo]))] for i in range(len(keys))]
            res["kalibrerat radval"][label] = round(cer_of(ch), 4)
            ch = [combo[int(np.argmax([conf[c][i] for c in combo]))] for i in range(len(keys))]
            res["okalibrerat radval"][label] = round(cer_of(ch), 4)
    best = [int(np.argmin([errs[m][i] for m in range(len(data))])) for i in range(len(keys))]
    res["facit-val alla (övre gräns)"] = round(cer_of(best), 4)
    if args.save:
        # Kurvor anpassade på alla (rena) rader, för tjänstens läge "max"
        f = ROOT / "models" / "combine_calibration.json"
        cal = json.loads(f.read_text())["models"] if f.exists() else {}   # behåll övriga modellers kurvor
        for m, name in enumerate(args.models):
            edges, rate = fit_curve(conf[m], errs[m], n)
            cal[name] = {"edges": [float(x) for x in edges], "rate": [float(x) for x in rate]}
        f.write_text(json.dumps(
            {"note": "radsäkerhet → förväntat teckenfel; anpassat på " + str(len(keys)) +
             " rader ur 15 oberoende arkiv (scripts/combo_calibrate.py --save)", "models": cal}, indent=1))
    out = COMBO / "calibrated.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("rader:", res["rader"])
    for k, v in sorted(res["ensam"].items(), key=lambda x: x[1]):
        print(f"  ensam  {v:.4f}  {k}")
    top = sorted(res["kalibrerat radval"].items(), key=lambda x: x[1])[:12]
    for k, v in top:
        print(f"  kalib. {v:.4f}  (okalib. {res['okalibrerat radval'][k]:.4f})  {k}")
    print("  facit-val alla:", res["facit-val alla (övre gräns)"])


if __name__ == "__main__":
    main()
