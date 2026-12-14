"""Lokal HTR för historisk svensk handskrift (bygger på Riksarkivets modeller)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
