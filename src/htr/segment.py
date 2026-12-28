"""Dokumentsegmentering: textregioner → textrader → radbilder, med läsordning.

Modeller (Riksarkivet, CC-BY-4.0, körs med Ultralytics):
  - yolo26s-handwritten-regions-2            : textregioner på helsida
  - yolo26s-handwritten-lines-within-regions-2: rader inom en utskuren region
  - yolo26s-handwritten-lines-2              : rader på helsida (reserv om inga regioner hittas)

Radbilder skärs ut som i Riksarkivets träningsdata: polygonen maskas ut och
placeras mot vit bakgrund, med polygonens omslutande rektangel som storlek.
"""
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import MODELS

REGION_MODEL = MODELS / "yolo26s-handwritten-regions-2" / "model.pt"
LINE_MODEL = MODELS / "yolo26s-handwritten-lines-within-regions-2" / "model.pt"
PAGE_LINE_MODEL = MODELS / "yolo26s-handwritten-lines-2" / "model.pt"


@dataclass
class Line:
    polygon: list[tuple[int, int]]      # helsidans koordinater
    bbox: tuple[int, int, int, int]     # x0, y0, x1, y1
    conf: float
    id: str = ""


@dataclass
class Region:
    polygon: list[tuple[int, int]]
    bbox: tuple[int, int, int, int]
    conf: float
    kind: str = "main"                  # "main" eller "marginal"
    page: int = 0                       # 0 = vänster/enda sida, 1 = höger sida i uppslag
    lines: list[Line] = field(default_factory=list)
    id: str = ""


def _bbox(poly):
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def _area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _inter(a, b):
    return _area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def crop_line(img: Image.Image, polygon, pad: int = 0) -> Image.Image:
    """Polygonen mot vit bakgrund. pad > 0 vidgar masken (skyddar uppstaplar/nedstaplar)."""
    x0, y0, x1, y1 = _bbox(polygon)
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(img.width, x1 + pad), min(img.height, y1 + pad)
    crop = img.crop((x0, y0, x1, y1))
    mask = Image.new("L", crop.size, 0)
    ImageDraw.Draw(mask).polygon([(x - x0, y - y0) for x, y in polygon], fill=255)
    if pad:
        mask = mask.filter(ImageFilter.MaxFilter(2 * (pad // 2) + 1))
    white = Image.new("RGB", crop.size, (255, 255, 255))
    return Image.composite(crop, white, mask)


def extend_ends(polygons, frac: float, width: int):
    """Förlänger varje radkontur åt vänster och höger med frac × radhöjden (bara längs raden).
    Motiv: segmenteringen klipper ibland av radens första/sista ord eller siffra. Förlängningen
    stannar halvvägs till närmaste rad på samma höjd (registerfält, uppslagets andra sida)."""
    if frac <= 0:
        return [list(p) for p in polygons]
    boxes = [_bbox(p) for p in polygons]
    out = []
    for i, (poly, (x0, y0, x1, y1)) in enumerate(zip(polygons, boxes)):
        h = max(1, y1 - y0)
        d_left = d_right = frac * h
        for j, (a0, b0, a1, b1) in enumerate(boxes):
            if j == i or min(y1, b1) - max(y0, b0) < 0.5 * min(h, b1 - b0):
                continue                     # inte på samma höjd
            if a1 <= x0 + 2:                 # granne till vänster
                d_left = min(d_left, max(0, (x0 - a1) / 2))
            elif a0 >= x1 - 2:               # granne till höger
                d_right = min(d_right, max(0, (a0 - x1) / 2))
        edge = 0.5 * h                       # punkter inom en halv radhöjd från ändarna flyttas
        out.append([(max(0, int(x - d_left)) if x <= x0 + edge else
                     min(width - 1, int(x + d_right)) if x >= x1 - edge else x, y) for x, y in poly])
    return out


def is_spread(width, height, two_page="auto") -> bool:
    """Uppslag (två sidor) om two_page="always", eller vid "auto" när bilden är bredare än hög."""
    return two_page == "always" or (two_page == "auto" and width > 1.1 * height)


def find_gutter(lines, width) -> int:
    """Bokryggens x-läge: den lodlinje i mittersta tredjedelen som korsas av minst antal rader
    (vid lika: närmast mitten). Robustare än width/2 när uppslaget är snett fotograferat."""
    best, best_cost = width // 2, None
    for x in range(int(0.35 * width), int(0.65 * width), max(1, width // 200)):
        cost = (sum(ln.bbox[0] < x < ln.bbox[2] for ln in lines), abs(x - width / 2))
        if best_cost is None or cost < best_cost:
            best, best_cost = x, cost
    return best


def build_rows(lines, max_shift=0.5, max_xoverlap=0.3):
    """Grupperar radfragment till visuella tabellrader (register, räkenskaper, kyrkoböcker).

    Ett fragment hör till en rad om dess vertikala mittpunkt ligger inom max_shift × (minsta
    radhöjden) från radens mittpunkt och det inte överlappar radens fragment i sidled (> 30 %).
    Raderna ordnas uppifrån och ned, fragmenten vänster→höger.
    """
    rows = []   # [{"cy": float, "h": float, "lines": [...]}, ...]
    for ln in sorted(lines, key=lambda l: (l.bbox[1] + l.bbox[3]) / 2):
        cy, h, w = (ln.bbox[1] + ln.bbox[3]) / 2, ln.bbox[3] - ln.bbox[1], ln.bbox[2] - ln.bbox[0]
        best, best_d = None, None
        for row in rows:
            d = abs(cy - row["cy"])
            if d > max_shift * min(h, row["h"]):
                continue
            if any(max(0, min(ln.bbox[2], o.bbox[2]) - max(ln.bbox[0], o.bbox[0]))
                   > max_xoverlap * min(w, o.bbox[2] - o.bbox[0]) for o in row["lines"]):
                continue
            if best_d is None or d < best_d:
                best, best_d = row, d
        if best is None:
            rows.append({"cy": cy, "h": h, "lines": [ln]})
        else:
            best["lines"].append(ln)
            n = len(best["lines"])
            best["cy"] = (best["cy"] * (n - 1) + cy) / n
            best["h"] = sorted(l.bbox[3] - l.bbox[1] for l in best["lines"])[n // 2]
    rows.sort(key=lambda r: r["cy"])
    return [sorted(r["lines"], key=lambda l: l.bbox[0]) for r in rows]


def looks_like_table(lines, min_share=0.3, max_width_ratio=0.5) -> bool:
    """Registerlayout? Ja om ≥ 30 % av fragmenten delar rad med andra och de smalare
    fragmenten typiskt är < halva radens bredaste (bred textcell + smala kolumner).
    Två jämnbreda textspalter (löptext) ger kvoter nära 1 och klassas därför inte som tabell."""
    if len(lines) < 4:
        return False
    rows = [r for r in build_rows(lines) if len(r) > 1]
    shared = sum(len(r) for r in rows)
    if shared < min_share * len(lines):
        return False
    ratios = []
    for r in rows:
        widths = sorted((l.bbox[2] - l.bbox[0] for l in r), reverse=True)
        ratios += [w / widths[0] for w in widths[1:]]
    ratios.sort()
    return ratios[len(ratios) // 2] < max_width_ratio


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


class Segmenter:
    def __init__(self, device: str | None = None, conf: float = 0.3, imgsz: int = 1024,
                 extra_conf: float = 0.2):
        from ultralytics import YOLO  # importeras sent: kräver env.sh (offline, ingen telemetri)
        self.regions = YOLO(str(REGION_MODEL), task="segment")
        self.lines = YOLO(str(LINE_MODEL), task="segment")
        self.page_lines = YOLO(str(PAGE_LINE_MODEL), task="segment")
        self.device, self.conf, self.imgsz = device, conf, imgsz
        # Lägre tröskel för kompletteringen: rader som regionernas radmodell missat (t.ex. ensamma
        # summor och "Flyttes" längst ner i räkenskaper) får ofta 0,2–0,3 i helsidesmodellen.
        self.extra_conf = extra_conf

    def _predict(self, model, images, conf=None):
        res = model.predict(images, conf=self.conf if conf is None else conf, imgsz=self.imgsz, device=self.device,
                            verbose=False, retina_masks=True)
        out = []
        for r in res:
            items = []
            if r.masks is not None:
                for poly, c in zip(r.masks.xy, r.boxes.conf.tolist()):
                    if len(poly) >= 3:
                        p = [(int(round(x)), int(round(y))) for x, y in poly]
                        items.append((p, float(c)))
            out.append(items)
        return out

    def segment(self, img: Image.Image, two_page: str = "auto", complement: bool = True) -> list[Region]:
        """complement=True: kör även radmodellen för helsidor och lägg till rader som ingen
        region täcker (t.ex. smala registerkolumner som regionmodellen missar)."""
        img = img.convert("RGB")
        self._two_page = two_page
        regions = [Region(p, _bbox(p), c) for p, c in self._predict(self.regions, [img])[0]]
        regions = self._drop_nested(regions)

        if regions:
            crops = [img.crop(r.bbox) for r in regions]
            for r, found in zip(regions, self._predict(self.lines, crops)):
                ox, oy = r.bbox[0], r.bbox[1]
                for p, c in found:
                    p = [(x + ox, y + oy) for x, y in p]
                    r.lines.append(Line(p, _bbox(p), c))
            if complement:
                self._add_uncovered_lines(img, regions)
        else:
            # Reserv: inga regioner → radmodellen för helsidor; en region per sida i uppslaget
            found = self._predict(self.page_lines, [img], conf=min(self.conf, self.extra_conf))[0]
            lines = self._add_weak([Line(p, _bbox(p), c) for p, c in found if c >= self.conf],
                                   [pc for pc in found if pc[1] < self.conf])
            if lines:
                W, H = img.width, img.height
                gutter = find_gutter(lines, W) if is_spread(W, H, two_page) else W
                for x0, x1 in ((0, gutter), (gutter, W)):
                    part = [ln for ln in lines if x0 <= (ln.bbox[0] + ln.bbox[2]) / 2 < x1]
                    if part:
                        poly = [(x0, 0), (x1, 0), (x1, H), (x0, H)]
                        regions.append(Region(poly, (x0, 0, x1, H), 1.0, lines=part))

        self._order(regions, img.width, img.height, two_page)
        return regions

    def _add_uncovered_lines(self, img, regions, thr=0.3):
        """Rader från helsidesmodellen som till < 30 % överlappar befintliga rader samlas i en
        extra region per sida (kind="extra")."""
        have = [ln.bbox for r in regions for ln in r.lines]
        extra = []
        found = sorted(self._predict(self.page_lines, [img], conf=self.extra_conf)[0], key=lambda pc: -pc[1])
        for p, c in found:   # säkrast först, så att överlappande dubbletter av samma rad faller bort
            b = _bbox(p)
            if all(_inter(b, h) < thr * min(_area(b), _area(h)) for h in have):
                extra.append(Line(p, b, c))
                have.append(b)
        W, H = img.width, img.height
        gutter = find_gutter([ln for r in regions for ln in r.lines] + extra, W) \
            if is_spread(W, H, self._two_page) else W
        for x0, x1 in ((0, gutter), (gutter, W)):
            part = [ln for ln in extra if x0 <= (ln.bbox[0] + ln.bbox[2]) / 2 < x1]
            if part:
                bb = (min(l.bbox[0] for l in part), min(l.bbox[1] for l in part),
                      max(l.bbox[2] for l in part), max(l.bbox[3] for l in part))
                poly = [(bb[0], bb[1]), (bb[2], bb[1]), (bb[2], bb[3]), (bb[0], bb[3])]
                regions.append(Region(poly, bb, 0.0, kind="extra", lines=part))

    @staticmethod
    def _add_weak(lines, weak, thr=0.3):
        """Lägg till svaga rader (under ordinarie tröskel) bara där ingen annan rad finns.
        Säkrast först, så att överlappande dubbletter av samma svaga rad faller bort."""
        lines = list(lines)
        for p, c in sorted(weak, key=lambda pc: -pc[1]):
            b = _bbox(p)
            if all(_inter(b, k.bbox) < thr * min(_area(b), _area(k.bbox)) for k in lines):
                lines.append(Line(p, b, c))
        return lines

    @staticmethod
    def _drop_nested(regions, thr=0.8):
        """Släng regioner som till >80 % ligger inuti en större region (dubbletter)."""
        regions = sorted(regions, key=lambda r: -_area(r.bbox))
        kept = []
        for r in regions:
            if all(_inter(r.bbox, k.bbox) < thr * _area(r.bbox) for k in kept):
                kept.append(r)
        return kept

    @staticmethod
    def _columns_order(regs, thr=0.5):
        """Spalter: regioner som överlappar vertikalt med ≥ 50 % av den *högre* regionens höjd
        bildar en "rad" och läses vänster→höger; raderna läses uppifrån och ned.
        (Jämförelse mot den högre regionen gör att en låg rubrik ovanför två spalter
        inte slås ihop med spalterna.)"""
        groups = []
        for r in sorted(regs, key=lambda r: r.bbox[1]):
            for g in groups:
                top, bot = min(x.bbox[1] for x in g), max(x.bbox[3] for x in g)
                ov = min(bot, r.bbox[3]) - max(top, r.bbox[1])
                if ov >= thr * max(bot - top, r.bbox[3] - r.bbox[1]):
                    g.append(r)
                    break
            else:
                groups.append([r])
        return [r for g in groups for r in sorted(g, key=lambda r: r.bbox[0])]

    @staticmethod
    def _order(regions, width, height, two_page):
        """Läsordning: sida (vänster→höger) → huvudtext uppifrån och ned → marginalia.

        Uppslag antas om two_page="always", eller vid "auto" när bilden är bredare än hög.
        Marginalia = region smalare än 45 % av sidans bredaste region.
        """
        spread = is_spread(width, height, two_page)
        gutter = find_gutter([ln for r in regions for ln in r.lines], width) if spread else width
        for r in regions:
            cx = (r.bbox[0] + r.bbox[2]) / 2
            r.page = int(cx > gutter)
        for page in {r.page for r in regions}:
            on_page = [r for r in regions if r.page == page]
            widest = max(r.bbox[2] - r.bbox[0] for r in on_page)
            for r in on_page:
                if r.kind != "extra":
                    r.kind = "marginal" if (r.bbox[2] - r.bbox[0]) < 0.45 * widest and len(on_page) > 1 else "main"
        ordered = []
        for page in sorted({r.page for r in regions}):
            for kind in ("main", "marginal", "extra"):
                ordered += Segmenter._columns_order([r for r in regions if r.page == page and r.kind == kind])
        regions[:] = ordered
        for i, r in enumerate(regions):
            r.id = f"r{i + 1}"
            r.lines.sort(key=lambda ln: (ln.bbox[1] + ln.bbox[3]) / 2)
            for j, ln in enumerate(r.lines):
                ln.id = f"{r.id}l{j + 1}"
