#!/usr/bin/env python
"""Hur stor utskärning runt raden ska igenkänningen få?

Prydnadsversaler (rubriker, summarader som "Flyttat") sticker ofta ut ur radens polygon och klipps
bort av standardutskärningen (polygonmask, 4 px marginal). Skriptet jämför varianter:
  mask4    : polygonmask, 4 px (standard)
  mask16   : polygonmask, 16 px
  rect25   : rektangel utan mask, 25 % av radhöjden extra upptill och nertill
  rect50   : rektangel utan mask, 50 %

Facit:
  jonkoping : 39 sidor PAGE-XML (löptext; i Riksarkivets träning, så bara jämförelse mellan varianter)
  egna      : säkra rader i data/sessions (användarens granskning) + --extra id=text
"""
import argparse
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_pages import parse_page  # noqa: E402
from htr import DATA, RESULTS  # noqa: E402
from htr.metrics import cer_wer  # noqa: E402
from htr.recognizer import make_recognizer, preset  # noqa: E402
from htr.segment import _bbox, crop_line, extend_ends  # noqa: E402


def crop(img, poly, variant, others=None):
    if variant.startswith("ext"):     # ext50 = polygon + 4 px, ändarna förlängda 0,5 × radhöjd
        polys = [poly] + [q for q in (others or []) if q is not poly]
        return crop_line(img, extend_ends(polys, int(variant[3:]) / 100, img.width)[0], pad=4)
    if variant.startswith("mask"):
        return crop_line(img, poly, pad=int(variant[4:]))
    frac = int(variant[4:]) / 100
    x0, y0, x1, y1 = _bbox(poly)
    h = y1 - y0
    return img.crop((max(0, x0 - 4), max(0, int(y0 - frac * h)), min(img.width, x1 + 4),
                     min(img.height, int(y1 + frac * h))))


def jonkoping():
    for xml in sorted(Path(DATA / "jonkoping_pages").rglob("*.xml")):
        gt = parse_page(xml)
        if gt:
            yield xml.with_suffix(".jpg"), [(g["polygon"], g["text"], False) for g in gt], [g["polygon"] for g in gt]


def own(extra, heads):
    """Säkra rader ur sparade granskningar + extra facit. Tredje fältet: räknas som rubrik/prydnadsrad."""
    for d in sorted((DATA / "sessions").iterdir()):
        st_p = d / "line_status.json"
        if not st_p.exists() or any((d / f).exists() for f in ("owner.txt", "import.xml")):   # bara egna, lästa av Tyda
            continue
        res = json.loads((d / "result.json").read_text())
        st = json.loads(st_p.read_text())
        rev = json.loads((d / "reviewed.json").read_text()) if (d / "reviewed.json").exists() else {}
        items = []
        for r in res["regions"]:
            for ln in r["lines"]:
                key = f"{d.name[:8]}:{ln['id']}"
                ref = extra.get(key)
                if ref is None and st.get(ln["id"], {}).get("status") == "sure":
                    ref = rev.get(ln["id"], ln["diplomatic"])
                if ref is not None:
                    special = key in heads or bool(st.get(ln["id"], {}).get("special_script"))
                    items.append((ln["polygon"], ref, special))
        if items:   # alla radkonturer på sidan behövs för att förlängningen ska stanna vid grannar
            yield d / "image.jpg", items, [ln["polygon"] for r in res["regions"] for ln in r["lines"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models/multicentury-htr-model,models/trocr-base-handwritten-hist-swe-2")
    ap.add_argument("--variants", default="mask4,mask16,rect25,rect50")
    ap.add_argument("--extra", nargs="*", default=[], help="jobb8:radid=facit (rader som inte är sparade som säkra)")
    ap.add_argument("--headings", nargs="*", default=[], help="jobb8:radid som räknas som rubrik/prydnadsrad")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--tag", default="crop")
    ap.add_argument("--device", default=None, help="cpu när GPU:n är upptagen")
    ap.add_argument("--sets", default="jonkoping,egna")
    args = ap.parse_args()
    extra = dict(e.split("=", 1) for e in args.extra)
    heads = set(args.headings) | set(extra)
    variants = args.variants.split(",")
    want = args.sets.split(",")
    sets = {k: list(f()) for k, f in (("jonkoping", jonkoping), ("egna", lambda: own(extra, heads))) if k in want}
    summary = {}
    for mdir in args.models.split(","):
        rec = make_recognizer(Path(mdir), args.device)
        s = preset("fast", batch_size=args.batch_size)
        mname = Path(mdir).name
        for name, pages in sets.items():
            for v in variants:
                rows = []   # (ref, hyp, rubrik)
                for img_path, items, allp in pages:
                    img = Image.open(img_path).convert("RGB")
                    texts = rec.recognize([crop(img, p, v, allp) for p, _, _ in items], s)
                    rows += [(ref, hyp, sp) for (_, ref, sp), hyp in zip(items, texts)]
                parts = {"alla": rows}
                if name == "egna":
                    parts = {"rubriker": [r for r in rows if r[2]], "övriga": [r for r in rows if not r[2]]}
                for part, rr in parts.items():
                    if not rr:
                        continue
                    m = cer_wer([r[0] for r in rr], [r[1] for r in rr])
                    summary[f"{mname}|{name}|{part}|{v}"] = {"cer": m["cer"], "lines": m["lines"]}
                    print(f"{mname:32} {name:9} {part:8} {v:7} CER {m['cer']:.4f}  ({m['lines']} rader)", flush=True)
                if name == "egna":   # rubrikraderna i klartext: bara i terminalen, inte i resultatfilen
                    for ref, hyp, sp in rows:
                        if sp:
                            print(f"      {v:7} facit {ref!r:28} -> {hyp!r}", flush=True)
        del rec
    dest = RESULTS / "eval" / args.tag
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
