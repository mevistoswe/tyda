"""Läser Riksarkivets radbaserade dataset (parquet: image{bytes}, transcription)."""
import io
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from . import DATA

OOD_DIR = DATA / "eval_htr_out_of_domain_lines"


def archives(directory: Path = OOD_DIR) -> list[str]:
    """Arkivnamn, t.ex. '1887-1892_A0002409'."""
    return sorted(p.name.removesuffix("_eval_lines_1.parquet") for p in directory.glob("*.parquet"))


def load_lines(archive: str, directory: Path = OOD_DIR) -> list[dict]:
    """Rader i filordning (= läsordning i källan). Bilderna avkodas lat."""
    t = pq.read_table(directory / f"{archive}_eval_lines_1.parquet").to_pylist()
    return [{"image_bytes": r["image"]["bytes"], "text": r["transcription"],
             "archive": archive, "idx": i} for i, r in enumerate(t)]


def decode(image_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def sample_source(name: str, n: int, seed: int = 1234, directory: Path = DATA) -> list[dict]:
    """Deterministiskt urval av n rader ur ett nedladdat dataset (data/<name>/*.parquet)."""
    import random
    files = sorted((directory / name).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"inga parquet-filer i {directory / name} – kör scripts/download.py")
    meta = [(f, pq.read_metadata(f).num_rows) for f in files]
    index = [(f, i) for f, k in meta for i in range(k)]
    picked = sorted(random.Random(seed).sample(index, min(n, len(index))), key=lambda x: (str(x[0]), x[1]))
    out = []
    for f in files:
        wanted = {i for g, i in picked if g == f}
        if not wanted:
            continue
        # Läs i block: bildkolumnen är > 2 GB, vilket gör pyarrow.take på hela tabellen omöjligt
        offset = 0
        for batch in pq.ParquetFile(f).iter_batches(batch_size=512, columns=["image", "transcription"]):
            hit = [i for i in range(offset, offset + batch.num_rows) if i in wanted]
            if hit:
                rows = batch.take([i - offset for i in hit]).to_pylist()
                out += [{"image_bytes": r["image"]["bytes"], "text": r["transcription"], "archive": name,
                         "idx": i} for r, i in zip(rows, hit)]
            offset += batch.num_rows
    return out


def reviewed_lines(sessions: Path = DATA / "sessions", pad: int = 4, special_weight: int = 3) -> list[dict]:
    """Granskade rader från gränssnittet som träningsdata.

    status "sure"    → hela raden (granskad text, annars maskintexten som granskaren godkänt)
    status "partial" → bara de säkra orden ger träningssignal ("sure_words"); övriga ord maskas
    special_script   → raden tas med special_weight gånger (få exempel på avvikande skrift)
    Bara huvudkontots egna sidor tas med: inte andras (owner.txt) och inte importerade (import.xml).
    Varje rad får "page" = jobb-id, så att man kan dela upp per sida utan läckage.
    """
    import json
    from .segment import crop_line
    out = []
    for res_file in sorted(sessions.glob("*/result.json")):
        job = res_file.parent
        if (job / "owner.txt").exists():   # en annan användares sida: aldrig träningsdata utan att hen sagt ja
            continue
        if (job / "import.xml").exists():   # importerad text: ursprung och villkor är inte kontrollerade
            continue
        st_file, legacy = job / "line_status.json", job / "review_state.json"
        status = json.loads(st_file.read_text()) if st_file.exists() else {}
        all_sure = legacy.exists() and json.loads(legacy.read_text()).get("verified")
        if not status and not all_sure:
            continue
        result = json.loads(res_file.read_text())
        reviewed = json.loads((job / "reviewed.json").read_text()) if (job / "reviewed.json").exists() else {}
        img = None
        for r in result["regions"]:
            for ln in r["lines"]:
                st = status.get(ln["id"], {})
                kind = "sure" if all_sure else st.get("status", "none")
                if kind not in ("sure", "partial"):
                    continue
                text = " ".join(reviewed.get(ln["id"], ln["diplomatic"]).split())
                if not text:
                    continue
                img = img or Image.open(job / "image.jpg").convert("RGB")
                buf = io.BytesIO()
                crop_line(img, ln["polygon"], pad).save(buf, format="PNG")
                item = {"image_bytes": buf.getvalue(), "text": text, "archive": "reviewed",
                        "page": job.name, "idx": ln["id"],
                        "sure_words": None if kind == "sure" else st.get("sure", []),
                        "special_script": bool(st.get("special_script"))}
                out += [item] * (special_weight if item["special_script"] else 1)
    return out
