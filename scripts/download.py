#!/usr/bin/env python3
"""Hämtar modeller och testdata från Hugging Face, låsta till exakta commits.

- Bara listade filer hämtas (t.ex. aldrig handler.py eller tensorboard-loggar).
- Varje LFS-fil kontrolleras mot den sha256 som Hugging Face publicerar.
- Resultatet (repo, commit, fil, sha256) skrivs till models/MANIFEST.json resp.
  data/MANIFEST.json så att körningen går att upprepa exakt.

Använder bara standardbiblioteket. Kör:  python3 -I scripts/download.py [--service-only] [--pin]
--service-only : bara modellerna tjänsten använder (ca 8 GB), inga jämförelsemodeller eller testdata.
--pin  : slå upp senaste commit och skriv den till scripts/pins.json (görs en gång).
Utan --pin används commits från pins.json.
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PINS = ROOT / "scripts" / "pins.json"

TROCR_FILES = [
    "config.json", "generation_config.json", "model.safetensors", "merges.txt",
    "preprocessor_config.json", "special_tokens_map.json", "tokenizer.json",
    "tokenizer_config.json", "vocab.json", "README.md",
]
YOLO_FILES = ["model.pt", "args.yaml", "config.json", "README.md", "results.csv"]

REPOS = {
    # (typ, repo-id): filer (None = alla .parquet i roten)
    ("model", "Riksarkivet/trocr-base-handwritten-hist-swe-2"): TROCR_FILES,
    ("model", "Riksarkivet/trocr-base-handwritten-hist-swe-1"): TROCR_FILES,
    ("model", "Riksarkivet/yolo26s-handwritten-regions-2"): YOLO_FILES,
    ("model", "Riksarkivet/yolo26s-handwritten-lines-within-regions-2"): YOLO_FILES,
    ("model", "Riksarkivet/yolo26s-handwritten-lines-2"): YOLO_FILES,
    # SATRN (MMOCR, MIT): annan arkitektur – kandidat för kombination. config.py är MMOCR-konfiguration
    # som Python-kod; den läses som text och körs aldrig. model.pth är pickle → granskas med pickletools.
    ("model", "Riksarkivet/satrn_htr"): ["config.json", "config.py", "dictionary.txt", "model.pth", "README.md"],
    # Finska Nationalarkivet: TrOCR-large, svenska + finska 1500–1900-tal (Apache-2.0).
    # pytorch_model.bin är pickle → granskas och konverteras till safetensors (scripts/convert_bin.py).
    ("model", "Kansallisarkisto/multicentury-htr-model"): [
        "config.json", "generation_config.json", "merges.txt", "preprocessor_config.json", "pytorch_model.bin",
        "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json", "README.md"],
    # Teckenbaserad TrOCR-large (CC-BY-4.0). Läses av ByteLineRecognizer, inte av transformers egen tokenizer.
    ("model", "Riksarkivet/swedish-lion-trocr-large-handwritten-char"): [
        "config.json", "generation_config.json", "model.safetensors", "preprocessor_config.json",
        "tokenizer_config.json", "README.md"],
    ("dataset", "Riksarkivet/eval_htr_out_of_domain_lines"): None,
    # Publika träningsdata (ingick i basmodellens träning) – för periodspecialister och replay.
    # En fil per källa räcker för begränsade experiment.
    ("dataset", "Riksarkivet/goteborgs_poliskammare_fore_1900_lines"): ["goteborgs_poliskammare_fore_1900_lines_1.parquet"],
    ("dataset", "Riksarkivet/frihetstidens_utskottshandlingar_lines"): ["frihetstidens_utskottshandlingar_lines_1.parquet"],
    ("dataset", "Riksarkivet/bergskollegium_relationer_och_skrivelser_lines"): ["bergskollegium_relationer_och_skrivelser_lines_1.parquet"],
    ("dataset", "Riksarkivet/alvsborgs_losen_lines"): ["alvsborgs_losen_lines_1.parquet"],
    ("dataset", "Riksarkivet/trolldomskommissionen_lines"): ["trolldomskommissionen_lines_1.parquet"],
    # Helsidor + PAGE-XML för funktionstest av segmentering (ingick i Riksarkivets träning).
    # Repots laddningsskript (.py) hämtas medvetet inte.
    ("dataset", "Riksarkivet/jonkopings_radhusratts_och_magistrat_seg"): [
        f"data/{kind}/jonkopings_radhusratts_och_magistrat_seg_{kind}_{i}.tar.gz"
        for kind in ("images", "page_xmls") for i in (1, 2)],
}

# Det tjänsten behöver (ca 8 GB). Resten är jämförelsemodeller och testdata för mätningarna.
SERVICE = {"Kansallisarkisto/multicentury-htr-model", "Riksarkivet/trocr-base-handwritten-hist-swe-2",
           "Riksarkivet/swedish-lion-trocr-large-handwritten-char",
           "Riksarkivet/yolo26s-handwritten-regions-2", "Riksarkivet/yolo26s-handwritten-lines-within-regions-2",
           "Riksarkivet/yolo26s-handwritten-lines-2"}

API = "https://huggingface.co/api"


def get_json(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--service-only", action="store_true",
                    help="bara modellerna tjänsten använder (ca 8 GB), inga testdata")
    args = ap.parse_args()

    pins = json.loads(PINS.read_text()) if PINS.exists() else {}
    manifests = {"model": [], "dataset": []}

    for (kind, repo), files in REPOS.items():
        if args.service_only and repo not in SERVICE:
            continue
        plural = "models" if kind == "model" else "datasets"
        if args.pin or repo not in pins:
            pins[repo] = get_json(f"{API}/{plural}/{repo}")["sha"]
        rev = pins[repo]
        tree = get_json(f"{API}/{plural}/{repo}/tree/{rev}?recursive=true")
        entries = {e["path"]: e for e in tree if e["type"] == "file"}
        wanted = files or sorted(p for p in entries if p.endswith(".parquet"))

        base = ROOT / ("models" if kind == "model" else "data") / repo.split("/")[1]
        base.mkdir(parents=True, exist_ok=True)
        for name in wanted:
            e = entries[name]
            dest = base / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            expected = e.get("lfs", {}).get("oid")  # sha256 för LFS-filer
            if not (dest.exists() and dest.stat().st_size == e["size"]
                    and (expected is None or sha256(dest) == expected)):
                prefix = "" if kind == "model" else "datasets/"
                url = f"https://huggingface.co/{prefix}{repo}/resolve/{rev}/{name}"
                print(f"hämtar {repo}/{name} ({e['size'] / 1e6:.1f} MB)", flush=True)
                tmp = dest.with_suffix(dest.suffix + ".part")
                urllib.request.urlretrieve(url, tmp)
                tmp.rename(dest)
            digest = sha256(dest)
            if expected and digest != expected:
                sys.exit(f"FEL: sha256 stämmer inte för {dest}")
            manifests[kind].append({"repo": repo, "revision": rev, "file": name,
                                    "size": e["size"], "sha256": digest})

    PINS.write_text(json.dumps(pins, indent=2) + "\n")
    (ROOT / "models" / "MANIFEST.json").write_text(json.dumps(manifests["model"], indent=2))
    if manifests["dataset"]:
        (ROOT / "data" / "MANIFEST.json").write_text(json.dumps(manifests["dataset"], indent=2))
    print("klart; alla kontrollsummor stämmer")


if __name__ == "__main__":
    main()
