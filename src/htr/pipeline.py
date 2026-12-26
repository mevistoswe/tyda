"""Helsidestranskribering: segmentering → radigenkänning → strukturerat resultat.

Resultatet håller isär textlager:
  diplomatic : modellens utdata ordagrant (källnära, historisk stavning bevarad)
  reviewed   : mänskligt granskad text (sätts av användaren, aldrig av modellen)
  modernized : härledd, regelbaserad modernisering – inte källtext
"""
import json
import time
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import torch
from PIL import Image

from . import ROOT
from .modernize import modernize_lines
from .recognizer import DecodeSettings, LineRecognizer
from .segment import Segmenter, build_rows, crop_line, extend_ends, looks_like_table


def _calibration() -> dict:
    """Kurvor radsäkerhet → förväntat teckenfel per modell (models/combine_calibration.json).
    Utan kurva för båda modellerna jämförs säkerheten rakt av."""
    f = ROOT / "models" / "combine_calibration.json"
    return json.loads(f.read_text())["models"] if f.exists() else {}


def _expected_err(curve: dict, conf: float) -> float:
    import bisect
    import math
    x = math.log(min(max(1 - conf, 1e-6), 1))
    i = min(max(bisect.bisect_right(curve["edges"], x) - 1, 0), len(curve["rate"]) - 1)
    return curve["rate"][i]


def make_recognizer(model_dir, device):
    """TrOCR-modeller via LineRecognizer; SATRN (känns igen på dictionary.txt) via SatrnRecognizer."""
    if (Path(model_dir) / "dictionary.txt").exists():
        from .satrn import SatrnRecognizer
        return SatrnRecognizer(model_dir, device=device)
    return LineRecognizer(model_dir, device=device)


def _rel(path) -> str:
    rd = Path(path).resolve()
    return str(rd.relative_to(ROOT)) if rd.is_relative_to(ROOT) else str(rd)


class HTRPipeline:
    def __init__(self, recognizer_dir, device: str | None = None, line_pad: int = 4,
                 combine_dirs: list | None = None, line_extend: float = 0.0):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.recognizer = LineRecognizer(recognizer_dir, device=self.device)
        self.combine_dirs = list(combine_dirs or [])
        self._extra = None   # laddas först när läget "max" används
        self.segmenter = Segmenter(device=self.device)
        self.line_pad = line_pad
        self.line_extend = line_extend
        self.recognizer_dir = _rel(recognizer_dir)

    def extra_recognizers(self):
        if self._extra is None:
            self._extra = [(_rel(d), make_recognizer(d, self.device)) for d in self.combine_dirs]
        return self._extra

    def transcribe(self, img: Image.Image, settings: DecodeSettings = DecodeSettings(),
                   two_page: str = "auto", layout: str = "auto", combine: bool = False) -> dict:
        """layout: "text" (löptext, läs region för region), "table" (register: fragment på samma
        höjd bildar en rad över hela sidan) eller "auto" (avgörs per sida, se looks_like_table)."""
        img = img.convert("RGB")
        t0 = time.time()
        regions = self.segmenter.segment(img, two_page=two_page)
        t1 = time.time()
        lines = [ln for r in regions for ln in r.lines]
        polys = extend_ends([ln.polygon for ln in lines], self.line_extend, img.width)
        crops = [crop_line(img, p, self.line_pad) for p in polys]
        det, alts, models_used = self.recognize_crops(crops, settings, combine)
        t2 = time.time()
        return self._result(img, regions, lines, det, alts, models_used, combine, layout, settings, t0, t1, t2)

    def recognize_crops(self, crops, settings: DecodeSettings, combine: bool = False):
        """Läser färdiga radutsnitt. combine=True: Maxkvalitet (alla modeller, kalibrerat radval)."""
        det = self.recognizer.recognize_detailed(crops, settings) if crops else []
        models_used = [self.recognizer_dir]
        alts = [[] for _ in det]
        if combine and crops:
            cal = _calibration()
            score = lambda name, c: (_expected_err(cal[Path(name).name], c)   # noqa: E731
                                     if Path(name).name in cal and Path(self.recognizer_dir).name in cal else -c)
            best = [score(self.recognizer_dir, d["confidence"]) for d in det]
            # Maxkvalitet: varje modell läser raden; den läsning modellen själv är säkrast på väljs.
            # Alla läsningar sparas som alternativ (visas vid granskning).
            for d, a in zip(det, alts):
                a.append({"model": self.recognizer_dir, "text": d["text"], "confidence": round(d["confidence"], 3)})
            for name, rec in self.extra_recognizers():
                models_used.append(name)
                for i, d in enumerate(rec.recognize_detailed(crops, settings)):
                    alts[i].append({"model": name, "text": d["text"], "confidence": round(d["confidence"], 3)})
                    sc = score(name, d["confidence"])
                    if sc < best[i]:
                        det[i], best[i] = {**d, "source": name}, sc
        return det, alts, models_used

    def _result(self, img, regions, lines, det, alts, models_used, combine, layout, settings, t0, t1, t2):

        by_id = {ln.id: (d["text"], d["confidence"], d["words"], d.get("source", self.recognizer_dir), a)
                 for ln, d, a in zip(lines, det, alts)}
        out_regions = []
        for r in regions:
            out_lines = [{"id": ln.id, "polygon": ln.polygon, "bbox": ln.bbox,
                          "seg_conf": round(ln.conf, 3), "diplomatic": by_id[ln.id][0],
                          "confidence": round(by_id[ln.id][1], 3), "words": by_id[ln.id][2],
                          **({"source": by_id[ln.id][3], "alternatives": by_id[ln.id][4]} if combine else {})}
                         for ln in r.lines]
            out_regions.append({"id": r.id, "kind": r.kind, "page": r.page, "polygon": r.polygon,
                                "bbox": r.bbox, "seg_conf": round(r.conf, 3), "lines": out_lines})
        rows, page_layout = make_rows(regions, layout)
        return {
            "width": img.width, "height": img.height,
            "regions": out_regions,
            "rows": rows,
            "layout": page_layout,
            "text": rows_text(out_regions, rows, "diplomatic"),
            "models": {"recognizer": " + ".join(models_used), "segmentation": "Riksarkivet/yolo26s-handwritten-*-2"},
            "decode": vars(settings),
            "timing_s": {"segmentation": round(t1 - t0, 2), "recognition": round(t2 - t1, 2)},
            "n_lines": len(lines),
        }


def make_rows(regions, layout="auto"):
    """Läsrader för gränssnitt och export. Varje rad = lista av rad-id (fragment vänster→höger)."""
    rows, page_layout = [], {}
    for page in sorted({r.page for r in regions}):
        regs = [r for r in regions if r.page == page]
        lines = [ln for r in regs for ln in r.lines]
        mode = layout if layout in ("text", "table") else ("table" if looks_like_table(lines) else "text")
        page_layout[str(page)] = mode
        if mode == "table":
            groups = [(None, g) for g in build_rows(lines)]
        else:
            groups = [(r.id, [ln]) for r in regs for ln in r.lines]
        for region_id, g in groups:
            rows.append({"id": f"row{len(rows) + 1}", "page": page, "layout": mode,
                         "region": region_id, "lines": [ln.id for ln in g]})
    return rows, page_layout


def rows_text(regions: list, rows: list, layer: str = "diplomatic") -> dict:
    """Text i läsordning. Fragment på samma tabellrad skiljs med tab (klistras rätt i kalkylark).
    layer="reviewed" använder granskad text där den finns."""
    lines = {ln["id"]: ln for r in regions for ln in r["lines"]}

    def txt(i):
        ln = lines[i]
        return ln["reviewed"] if layer != "diplomatic" and ln.get("reviewed") is not None else ln["diplomatic"]

    out, mod, block, prev = [], [], [], None
    for row in rows:
        key = (row["page"], row["region"])
        if prev is not None and key != prev:
            out.append(""); mod.append(modernize_lines(block)); block = []
        prev = key
        t = "\t".join(txt(i) for i in row["lines"])
        out.append(t)
        if row["layout"] == "table":
            mod.append(" | ".join(modernize_lines([txt(i)]) for i in row["lines"]))
        else:
            block.append(t)
    if block:
        mod.append(modernize_lines(block))
    return {"diplomatic" if layer == "diplomatic" else "reviewed": "\n".join(out),
            "modernized": "\n".join(m for m in mod if m is not None)}


def _pts(poly):
    return " ".join(f"{int(x)},{int(y)}" for x, y in poly)


def to_page_xml(result: dict, image_filename: str, layer: str = "diplomatic") -> str:
    """PAGE XML (2013-07-15) – standardformat som läses av t.ex. Transkribus och eScriptorium.

    layer="reviewed" använder radernas "reviewed"-fält om de finns, annars diplomatic.
    """
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15">',
           f'<Metadata><Creator>lokal HTR; {escape(result["models"]["recognizer"])}; lager={layer}'
           f'</Creator></Metadata>',
           f'<Page imageFilename={quoteattr(image_filename)} imageWidth="{result["width"]}" '
           f'imageHeight="{result["height"]}">']
    for i, r in enumerate(result["regions"]):
        typ = "marginalia" if r["kind"] == "marginal" else "paragraph"
        out.append(f'<TextRegion id="{r["id"]}" type="{typ}" custom="readingOrder {{index:{i};}}">'
                   f'<Coords points="{_pts(r["polygon"])}"/>')
        for j, ln in enumerate(r["lines"]):
            text = ln.get("reviewed") if layer == "reviewed" and ln.get("reviewed") is not None else ln["diplomatic"]
            out.append(f'<TextLine id="{ln["id"]}" custom="readingOrder {{index:{j};}}">'
                       f'<Coords points="{_pts(ln["polygon"])}"/>'
                       f'<TextEquiv conf="{ln["confidence"]}"><Unicode>{escape(text)}</Unicode></TextEquiv>'
                       f'</TextLine>')
        out.append("</TextRegion>")
    out.append("</Page></PcGts>")
    return "\n".join(out)
