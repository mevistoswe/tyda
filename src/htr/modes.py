"""Lägen (modellval) som granskaren kan välja. Utan torch, så att webbdelen kan använda dem."""
import os
from pathlib import Path

from . import MODELS, ROOT

# Standard: Kansallisarkistos multicentury (TrOCR-large, sv+fi). Uppmätt CER 0,051 mot 0,067 för
# Riksarkivets swe-2 på 15 oberoende arkiv, bättre på alla 19 testarkiv (README, "Vilken modell").
MODEL_DIR = Path(os.environ.get("HTR_MODEL", MODELS / "multicentury-htr-model"))
LION = MODELS / "swedish-lion-trocr-large-handwritten-char"
SWE2 = MODELS / "trocr-base-handwritten-hist-swe-2"
# Läget "max" (Maxkvalitet): ytterligare modeller som läser varje rad; den säkraste läsningen väljs.
# Kommaseparerade kataloger, relativt projektet. Uppmätt nytta: se README, "Vilken modell".
COMBINE = [ROOT / d.strip() for d in os.environ.get("HTR_COMBINE", f"models/{LION.name}").split(",") if d.strip()]
# Läge → (namn i menyn, modellkataloger). Namnet None = bara i API:t.
MODES = {
    "fast": ("Snabb (multicentury)" if MODEL_DIR.name == "multicentury-htr-model" else f"Snabb ({MODEL_DIR.name})",
             [MODEL_DIR]),
    "lion": ("Svenska lejonet", [LION]),
    "swe2": ("swe-2 (minsta modellen)", [SWE2]),
    "max": (f"Maxkvalitet ({1 + len(COMBINE)} modeller)", [MODEL_DIR, *COMBINE]),
    "all": ("Alla tre (flest läsningar att jämföra)", [MODEL_DIR, LION, SWE2]),
    "accurate": (None, [MODEL_DIR]),
}


def missing(mode: str) -> list[str]:
    return [m.name for m in MODES[mode][1] if not any(m.glob("*.safetensors"))]


def available() -> list[dict]:
    """Lägen vars modeller är hämtade på den här datorn."""
    return [{"id": k, "label": label} for k, (label, _) in MODES.items() if not missing(k)]
