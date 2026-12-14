"""Mäter om två igenkänningsmodeller kan kombineras (t.ex. swe-2 + swe-1).

Steg 1 (GPU): varje modell läser alla testrader; text, radsäkerhet och ordsäkerhet sparas i
  results/eval/combo/<namn>.jsonl (hoppas över om filen redan finns).
Steg 2 (CPU): jämför strategier på samma rader:
  - A ensam, B ensam
  - radval: välj den rad som har högst radsäkerhet
  - ordval: para ihop orden (LCS på ord) och välj per ord den säkraste läsningen
  - facit-val: övre gräns, välj den bättre raden med facit (ej möjlig i praktiken)
  - förslag: för tveksamma ord i A (säkerhet < 0,5), hur ofta är B:s ord annorlunda, och rätt?

  python scripts/evaluate_combo.py --a models/trocr-base-handwritten-hist-swe-2 \
      --b models/trocr-base-handwritten-hist-swe-1
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from htr.data import archives, decode, load_lines  # noqa: E402
from htr.metrics import cer_wer, clean  # noqa: E402

OUT = ROOT / "results" / "eval" / "combo"


def run_model(spec: str, batch_size: int) -> Path:
    """spec = modellkatalog, valfritt med '@accurate' (strålsökning) som egen variant."""
    import torch
    from htr.recognizer import LineRecognizer, preset
    model_dir, _, mode = spec.partition("@")
    mode = mode or "fast"
    out = OUT / (Path(model_dir).name + ("" if mode == "fast" else f"@{mode}") + ".jsonl")
    if out.exists():
        print(f"{out.name} finns redan – hoppar över körningen")
        return out
    if (Path(model_dir) / "dictionary.txt").exists():   # SATRN (teckenbaserad, annan arkitektur)
        from htr.satrn import SatrnRecognizer
        rec = SatrnRecognizer(model_dir)
    else:
        rec = LineRecognizer(model_dir)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    tmp = out.with_suffix(".tmp")
    with tmp.open("w") as f:
        for name in archives():
            lines = load_lines(name)
            det = rec.recognize_detailed([decode(x["image_bytes"]) for x in lines], preset(mode, batch_size))
            for x, d in zip(lines, det):
                f.write(json.dumps({"archive": name, "idx": x["idx"], "ref": x["text"], **d},
                                   ensure_ascii=False) + "\n")
            print(f"  {Path(model_dir).name} {name}: {len(lines)} rader", flush=True)
    tmp.rename(out)
    print(f"{out.name}: {time.time() - t0:.0f} s, topp-VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    return out


def align(a: list[str], b: list[str]) -> list[tuple[int | None, int | None]]:
    """Parar ord: (i, j) för lika ord eller ersättningar i samma lucka, (i, None)/(None, j) annars."""
    n, m = len(a), len(b)
    L = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            L[i][j] = L[i + 1][j + 1] + 1 if a[i] == b[j] else max(L[i + 1][j], L[i][j + 1])
    pairs, i, j, ga, gb = [], 0, 0, [], []

    def flush():
        for k in range(max(len(ga), len(gb))):   # luckor paras ord för ord
            pairs.append((ga[k] if k < len(ga) else None, gb[k] if k < len(gb) else None))
        ga.clear(); gb.clear()

    while i < n or j < m:
        if i < n and j < m and a[i] == b[j]:
            flush(); pairs.append((i, j)); i += 1; j += 1
        elif j >= m or (i < n and L[i + 1][j] >= L[i][j + 1]):
            ga.append(i); i += 1
        else:
            gb.append(j); j += 1
    flush()
    return pairs


def word_vote(da: dict, db: dict) -> str:
    wa, wb = da["words"], db["words"]
    out = []
    for i, j in align([w["t"] for w in wa], [w["t"] for w in wb]):
        ca = wa[i]["c"] if i is not None else -1
        cb = wb[j]["c"] if j is not None else -1
        # Ett ord som bara finns i en läsning tas med om den läsningen är säkrare än 0,5
        if i is not None and (j is None and ca >= 0.5 or j is not None and ca >= cb):
            out.append(wa[i]["t"])
        elif j is not None and (i is None and cb >= 0.5 or i is not None and cb > ca):
            out.append(wb[j]["t"])
    return " ".join(out)


def line_choice(rows):
    """Välj per rad den läsning som har högst radsäkerhet."""
    return [max(r, key=lambda d: d["confidence"])["text"] for r in rows]


def main():
    import itertools
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["models/trocr-base-handwritten-hist-swe-2",
                                                     "models/trocr-base-handwritten-hist-swe-1"],
                    help="första = A (huvudmodell); 'katalog@accurate' = strålsökning")
    ap.add_argument("--exclude", nargs="*", default=[], help="arkiv som någon modell tränats på (läckage)")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--tag", default="summary")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    files = [run_model(m, args.batch_size) for m in args.models]
    names = [f.stem for f in files]
    data = []
    for f in files:
        d = {(r["archive"], r["idx"]): r for r in map(json.loads, f.open())}
        data.append(d)
    keys = [k for k in data[0] if k[0] not in set(args.exclude)]
    refs = [clean(data[0][k]["ref"]) for k in keys]

    def score(hyps):
        m = cer_wer(refs, [clean(h) for h in hyps])
        return {"cer": round(m["cer"], 4), "wer": round(m["wer"], 4)}

    res = {"rader": len(keys), "undantagna arkiv": args.exclude, "ensam": {}, "radval": {}}
    for n, d in zip(names, data):
        res["ensam"][n] = score([d[k]["text"] for k in keys])
    for size in range(2, len(names) + 1):
        for combo in itertools.combinations(range(len(names)), size):
            if 0 not in combo:
                continue   # huvudmodellen ingår alltid
            res["radval"][" + ".join(names[i] for i in combo)] = score(
                line_choice([[data[i][k] for i in combo] for k in keys]))
    res["facit-val alla (övre gräns)"] = score([
        min((data[i][k]["text"] for i in range(len(names))),
            key=lambda h, r=r: cer_wer([r], [clean(h)])["char_errors"] if r else 0)
        for r, k in zip(refs, keys)])
    if len(names) == 2:
        A = [data[0][k] for k in keys]; B = [data[1][k] for k in keys]
        res["ordval (säkraste ordet)"] = score([word_vote(a, b) for a, b in zip(A, B)])
    (OUT / f"{args.tag}.json").write_text(json.dumps({"models": args.models, **res}, ensure_ascii=False, indent=1))
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
