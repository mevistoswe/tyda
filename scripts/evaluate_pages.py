#!/usr/bin/env python
"""Helsidesutvärdering av segmentering + igenkänning mot PAGE-XML-facit.

För varje sida:
  oracle : facits radpolygoner → igenkänning (mäter bara igenkänningen)
  auto   : vår segmentering → igenkänning (hela kedjan)
Mått:
  sid-CER     : CER på hela sidans text (rader i läsordning, sammanfogade med mellanslag).
                Påverkas av både igenkänning, missade rader och läsordning.
  rad-recall  : andel facitrader som överlappar en hittad rad (IoU ≥ 0.5 på bbox)
  rad-precision: andel hittade rader som överlappar en facitrad

OBS: Jönköpingsmaterialet ingick i Riksarkivets träning (både HTR och segmentering),
så detta är ett funktionstest av kedjan – inte en oberoende kvalitetsmätning.
"""
import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from htr import DATA, RESULTS  # noqa: E402
from htr.metrics import cer_wer  # noqa: E402
from htr.pipeline import HTRPipeline  # noqa: E402
from htr.recognizer import DecodeSettings  # noqa: E402
from htr.segment import crop_line  # noqa: E402

NS = {"p": "http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15"}


def _ro(el):
    c = el.get("custom", "")
    try:
        return int(c.split("index:")[1].split(";")[0])
    except (IndexError, ValueError):
        return 0


def parse_page(xml_path):
    raw = Path(xml_path).read_bytes()
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw:  # PAGE XML behöver aldrig DTD/entiteter
        raise ValueError(f"avvisar XML med DTD/entiteter: {xml_path}")
    root = ET.fromstring(raw)
    page = root.find("p:Page", NS)
    order = {r.get("regionRef"): int(r.get("index")) for r in page.iter(f"{{{NS['p']}}}RegionRefIndexed")}
    regions = sorted(page.findall("p:TextRegion", NS), key=lambda r: order.get(r.get("id"), _ro(r)))
    lines = []
    for reg in regions:
        for tl in sorted(reg.findall("p:TextLine", NS), key=_ro):
            pts = [tuple(int(float(v)) for v in p.split(",")) for p in tl.find("p:Coords", NS).get("points").split()]
            te = tl.find("p:TextEquiv/p:Unicode", NS)
            text = (te.text or "") if te is not None else ""
            if len(pts) >= 3 and text.strip():
                lines.append({"polygon": pts, "text": text})
    return lines


def bbox(poly):
    xs, ys = zip(*poly)
    return min(xs), min(ys), max(xs), max(ys)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/trocr-base-handwritten-hist-swe-2")
    ap.add_argument("--pages", default=str(DATA / "jonkoping_pages"))
    ap.add_argument("--tag", default="pages_swe2")
    ap.add_argument("--line-pad", type=int, default=4)
    ap.add_argument("--line-extend", type=float, default=0.0, help="förläng radändar med x × radhöjden")
    args = ap.parse_args()

    pipe = HTRPipeline(args.model, line_pad=args.line_pad, line_extend=args.line_extend)
    s = DecodeSettings(batch_size=24)
    rows, o_refs, o_hyps, a_refs, a_hyps = [], [], [], [], []
    tp_r = n_gt = tp_p = n_pred = 0
    for xml in sorted(Path(args.pages).rglob("*.xml")):
        img = Image.open(xml.with_suffix(".jpg")).convert("RGB")
        gt = parse_page(xml)
        if not gt:
            continue
        ref_page = " ".join(g["text"] for g in gt)
        oracle = pipe.recognizer.recognize([crop_line(img, g["polygon"]) for g in gt], s)
        res = pipe.transcribe(img, s)
        auto_lines = [ln for r in res["regions"] for ln in r["lines"]]
        auto_page = " ".join(ln["diplomatic"] for ln in auto_lines)
        gb = [bbox(g["polygon"]) for g in gt]
        pb = [tuple(ln["bbox"]) for ln in auto_lines]
        rec_hits = sum(any(iou(g, p) >= 0.5 for p in pb) for g in gb)
        prec_hits = sum(any(iou(p, g) >= 0.5 for g in gb) for p in pb)
        tp_r += rec_hits; n_gt += len(gb); tp_p += prec_hits; n_pred += len(pb)
        o_refs.append(ref_page); o_hyps.append(" ".join(oracle))
        a_refs.append(ref_page); a_hyps.append(auto_page)
        row = {"page": xml.stem[-15:], "gt_lines": len(gt), "found_lines": len(pb),
               "oracle_cer": cer_wer([ref_page], [" ".join(oracle)])["cer"],
               "auto_cer": cer_wer([ref_page], [auto_page])["cer"],
               "line_recall": rec_hits / len(gb), "regions": len(res["regions"])}
        rows.append(row)
        print(f"{row['page']}  rader {len(gt):3}/{len(pb):3}  oracle CER {row['oracle_cer']:.3f}  "
              f"auto CER {row['auto_cer']:.3f}  recall {row['line_recall']:.2f}", flush=True)

    o, a = cer_wer(o_refs, o_hyps), cer_wer(a_refs, a_hyps)
    summary = {"model": args.model, "pages": len(rows), "line_pad": args.line_pad, "line_extend": args.line_extend,
               "oracle_segmentation": o, "auto_segmentation": a,
               "line_recall": tp_r / n_gt, "line_precision": tp_p / max(1, n_pred), "per_page": rows}
    out = RESULTS / "eval" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n{len(rows)} sidor | oracle CER {o['cer']:.4f} WER {o['wer']:.4f} | auto CER {a['cer']:.4f} "
          f"WER {a['wer']:.4f} | rad-recall {summary['line_recall']:.3f} precision {summary['line_precision']:.3f}")


if __name__ == "__main__":
    main()
