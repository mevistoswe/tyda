"""Text i läsordning och PAGE XML ur ett färdigt resultat. Ren textbehandling: webbdelen använder den utan torch."""
from xml.sax.saxutils import escape, quoteattr

from .modernize import modernize_lines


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
            conf = "" if ln["confidence"] is None else f' conf="{ln["confidence"]}"'   # None: importerad rad
            out.append(f'<TextLine id="{ln["id"]}" custom="readingOrder {{index:{j};}}">'
                       f'<Coords points="{_pts(ln["polygon"])}"/>'
                       f'<TextEquiv{conf}><Unicode>{escape(text)}</Unicode></TextEquiv>'
                       f'</TextLine>')
        out.append("</TextRegion>")
    out.append("</Page></PcGts>")
    return "\n".join(out)
