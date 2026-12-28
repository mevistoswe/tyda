"""Import av sidor från Transkribus, eScriptorium och andra tjänster som exporterar PAGE XML med bilder i en zip.

Filerna kommer utifrån. Därför packas inget upp till disk, allt läses med storleksgräns, XML med DTD avvisas och
webbadresser i filerna hämtas aldrig.
"""
import re
import statistics
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import PurePosixPath

from .export import rows_text
from .imaging import MAX_BYTES, read_image
from .segment import Line, Region, find_gutter, is_spread, make_rows
from .tasks import TaskError

MAX_FILES, MAX_PAGES, MAX_XML = 5000, 200, 8 * 1024 * 1024
MAX_LINES, MAX_POINTS = 5000, 2000
IMAGES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


class Skip(Exception):
    """Sidan kan inte importeras; texten förklarar varför för användaren."""


# --- XML ---

class _Builder(ET.TreeBuilder):
    def doctype(self, *_):   # PAGE behöver aldrig DTD; där göms entiteter som växer utan gräns
        raise Skip("XML-filen innehåller en DTD och avvisas")


def _xml(data: bytes) -> ET.Element:
    try:
        root = ET.fromstring(data, ET.XMLParser(target=_Builder()))
    except (ET.ParseError, ValueError, LookupError):
        raise Skip("XML-filen är trasig")
    for el in root.iter():   # namnrymden har olika årtal i olika versioner av PAGE
        el.tag = el.tag.rsplit("}", 1)[-1]
    return root


def _index(el) -> int:
    m = re.search(r"readingOrder\s*\{[^}]*index:\s*(\d{1,9})", el.get("custom", ""))
    return int(m.group(1)) if m else 10 ** 9


def _reading_order(page) -> dict[str, int]:
    order = {}

    def walk(el):
        for c in sorted(el, key=lambda c: int(c.get("index")) if (c.get("index") or "").isdecimal() else 10 ** 9):
            if c.get("regionRef"):
                order.setdefault(c.get("regionRef"), len(order))
            walk(c)
    if page.find("ReadingOrder") is not None:
        walk(page.find("ReadingOrder"))
    return order


def _text(line) -> str:
    """Radens text; bara ur ord för ord om raden själv saknar text. Stavningen rörs inte."""
    def own(el):
        found = sorted(el.findall("TextEquiv"), key=lambda t: int(t.get("index")) if (t.get("index") or "").isdecimal() else 0)
        return next((t for e in found if (t := e.findtext("Unicode") or "").strip()), "")
    text = own(line) or " ".join(filter(None, map(own, line.findall("Word"))))
    return re.sub(r"\s*[\r\n]+\s*", " ", text).strip()


def _bbox(pts):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


class _Scale:
    """Koordinaterna i XML-filen → bildens pixlar (exporten kan ha en annan storlek än bilden)."""

    def __init__(self, page, width, height):
        try:
            w, h = int(page.get("imageWidth")), int(page.get("imageHeight"))
        except (TypeError, ValueError):
            w, h = width, height
        if w <= 0 or h <= 0 or abs((w / h) / (width / height) - 1) > 0.02:
            raise Skip("bilden har andra proportioner än i XML-filen")
        self.fx, self.fy, self.w, self.h = width / w, height / h, width, height

    def points(self, el, name: str) -> list[tuple[int, int]]:
        c = el.find(name)
        if c is None:
            return []
        raw = c.get("points") or " ".join(f'{p.get("x")},{p.get("y")}' for p in c.findall("Point"))   # Point: PAGE 2010
        try:
            pts = [tuple(float(v) for v in p.split(",")) for p in raw.split()[:MAX_POINTS]]
            return [(round(min(max(x * self.fx, 0), self.w - 1)), round(min(max(y * self.fy, 0), self.h - 1)))
                    for x, y in pts]
        except (ValueError, OverflowError):
            return []


def _usable(pts) -> bool:
    if len(pts) < 3:
        return False
    x0, y0, x1, y1 = _bbox(pts)
    return x1 - x0 >= 4 and y1 - y0 >= 4


def _origin(root) -> dict:
    meta = root.find("Metadata")
    creator = (meta.findtext("Creator") or "") if meta is not None else ""
    tr = root.find(".//TranskribusMetadata")
    name = ("Transkribus" if tr is not None or "transkribus" in creator.lower()
            else "eScriptorium" if "escriptorium" in creator.lower()
            else "Tyda" if creator.startswith("lokal HTR") else "en annan tjänst")
    return {"from": name, "creator": creator[:300], "status": (tr.get("status") or "")[:40] if tr is not None else ""}


def parse(data: bytes):
    """XML-filens (rot, Page), eller None om det är något annat än PAGE (mets.xml, metadata.xml …)."""
    root = _xml(data)
    if root.tag.lower() == "alto":
        raise Skip("ALTO stöds inte än; välj PAGE XML vid exporten")
    page = root.find("Page") if root.tag == "PcGts" else None
    return None if page is None else (root, page)


def to_result(root, page, width: int, height: int) -> dict:
    """PAGE → samma struktur som när Tyda själv läst sidan. Rader utan modellsäkerhet (null) är importerade."""
    scale, order = _Scale(page, width, height), _reading_order(page)
    tables = page.find(".//TableRegion") is not None
    found = []   # (region, dess rader); celler i en tabell hör till tabellens region

    def walk(el, table):
        for r in el:
            if not r.tag.endswith("Region") and r.tag != "TableCell":
                continue
            if table is not None and r.tag in ("TableCell", "TextRegion"):
                table.extend(r.findall("TextLine"))
                walk(r, table)
            else:
                lines = r.findall("TextLine")
                found.append((r, lines))
                walk(r, lines if r.tag == "TableRegion" else None)
    walk(page, None)
    found.sort(key=lambda x: order.get(x[0].get("id"), len(order) + _index(x[0])))

    heights = [b[3] - b[1] for _, ls in found for ln in ls if _usable(p := scale.points(ln, "Coords")) and (b := _bbox(p))]
    high = statistics.median(heights) if heights else height / 40
    regions, texts, lost = [], {}, 0
    for el, els in found:
        lines = []
        for ln in sorted(els, key=_index):
            pts = scale.points(ln, "Coords")
            if not _usable(pts):   # bara grundlinje: rita en rad med sidans vanliga radhöjd runt den
                base = scale.points(ln, "Baseline")
                up = [(x, max(0, round(y - 0.75 * high))) for x, y in base]
                pts = up + [(x, min(height - 1, round(y + 0.25 * high))) for x, y in reversed(base)]
            if not _usable(pts):
                lost += bool(_text(ln))
                continue
            line = Line(pts, _bbox(pts), 1.0)
            texts[id(line)] = _text(ln)
            lines.append(line)
        if not els and any((t.findtext("Unicode") or "").strip() for t in el.findall("TextEquiv")):
            lost += 1   # text som bara finns för hela regionen
        if lines:
            poly = scale.points(el, "Coords")
            boxes = [ln.bbox for ln in lines]
            box = _bbox(poly) if _usable(poly) else (min(b[0] for b in boxes), min(b[1] for b in boxes),
                                                     max(b[2] for b in boxes), max(b[3] for b in boxes))
            if not _usable(poly):
                poly = [(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])]
            marginal = "marginalia" in (el.get("type"), *re.findall(r"type:\s*([\w-]+)", el.get("custom", "")))
            regions.append(Region(poly, box, 1.0, kind="marginal" if marginal else "main", lines=lines))
    all_lines = [ln for r in regions for ln in r.lines]
    if not any(texts.values()):
        raise Skip("sidan har ingen text på radnivå")
    if len(all_lines) > MAX_LINES:
        raise Skip(f"sidan har fler än {MAX_LINES} rader")

    gutter = find_gutter(all_lines, width) if is_spread(width, height) else width
    for r in regions:
        r.page = int((r.bbox[0] + r.bbox[2]) / 2 > gutter)
    regions.sort(key=lambda r: r.page)   # i övrigt behålls läsordningen från filen
    for i, r in enumerate(regions, 1):
        r.id = f"r{i}"
        for j, ln in enumerate(r.lines, 1):
            ln.id = f"r{i}l{j}"
    rows, layout = make_rows(regions, "table" if tables else "auto")
    out = [{"id": r.id, "kind": r.kind, "page": r.page, "polygon": r.polygon, "bbox": r.bbox, "seg_conf": None,
            "lines": [{"id": ln.id, "polygon": ln.polygon, "bbox": ln.bbox, "seg_conf": None,
                       "diplomatic": texts[id(ln)], "confidence": None, "words": [], "source": "import"}
                      for ln in r.lines]} for r in regions]
    origin = _origin(root)
    return {"width": width, "height": height, "regions": out, "rows": rows, "layout": layout,
            "text": rows_text(out, rows, "diplomatic"), "models": {"recognizer": f"import: {origin['from']}"},
            "n_lines": len(all_lines), "imported": {**origin, "lost": lost}}


# --- Zip ---

def _read(zf: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int) -> bytes:
    if info.flag_bits & 1:
        raise Skip("filen är lösenordsskyddad")
    try:
        with zf.open(info) as f:
            data = f.read(limit + 1)   # storleken som zip-filen uppger går inte att lita på
    except (zipfile.BadZipFile, zlib.error, NotImplementedError, OSError, EOFError, RuntimeError, ValueError):
        raise Skip("filen är trasig i zip-filen")
    if len(data) > limit:
        raise Skip("filen är för stor")
    return data


def _find_image(xml: PurePosixPath, wanted: str, images: dict[PurePosixPath, zipfile.ZipInfo]):
    """Bilden ligger bredvid XML-filen (eScriptorium) eller i katalogen ovanför (Transkribus)."""
    name, stem = PurePosixPath(wanted.replace("\\", "/")).name.lower(), xml.stem.lower()
    near = [p for folder in (xml.parent, xml.parent.parent) for p in images if p.parent == folder]
    for places in (near, list(images)):
        for same in (lambda p: p.name.lower() == name, lambda p: p.stem.lower() == stem):
            hits = [p for p in places if same(p)]
            if hits and (places is near or len(hits) == 1):   # långt bort: bara om det inte går att ta fel
                return images[hits[0]]
    raise Skip("bilden saknas i zip-filen; ta med bilderna vid exporten")


def read_zip(file):
    """Ger (namn, xml, bild, resultat) för varje sida, eller (namn, None, None, orsak) för en som inte gick."""
    try:
        zf = zipfile.ZipFile(file)
    except (zipfile.BadZipFile, ValueError, OSError, NotImplementedError):
        raise TaskError(415, "Filen är ingen zip-fil. Exportera PAGE XML med bilder och ladda upp zip-filen.")
    with zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if len(infos) > MAX_FILES:
            raise TaskError(413, f"zip-filen innehåller fler än {MAX_FILES} filer")
        paths = [(PurePosixPath(i.filename.replace("\\", "/")), i) for i in infos]
        paths = [(p, i) for p, i in paths if "__MACOSX" not in p.parts and not p.name.startswith(".")]
        images = {p: i for p, i in paths if p.suffix.lower() in IMAGES}
        pages = 0
        for path, info in sorted(((p, i) for p, i in paths if p.suffix.lower() == ".xml"), key=lambda x: x[0]):
            try:
                xml = _read(zf, info, MAX_XML)
                parsed = parse(xml)
                if parsed is None:
                    continue
                pages += 1
                if pages > MAX_PAGES:
                    yield path.name, None, None, f"högst {MAX_PAGES} sidor per zip-fil; dela upp exporten"
                    return
                root, page = parsed
                image_info = _find_image(path, page.get("imageFilename") or "", images)
                data = _read(zf, image_info, MAX_BYTES)
                try:
                    img = read_image(data)
                    try:
                        result = to_result(root, page, *img.size)
                    except Skip:
                        flat = read_image(data, rotate=False)   # koordinaterna kan gälla bilden innan kameran vridit den
                        if flat.size == img.size:
                            raise
                        img, result = flat, to_result(root, page, *flat.size)
                except TaskError as e:
                    raise Skip(e.message)
                result["filename"] = PurePosixPath(image_info.filename.replace("\\", "/")).name[:200]
                yield path.name, xml, img, result
            except Skip as e:
                yield path.name, None, None, str(e)
            except RecursionError:
                yield path.name, None, None, "XML-filen är nästlad i för många nivåer"
