"""Gränser, så att ett konto inte kan fylla disken eller uppta läsaren för alla andra.

Gränserna per konto gäller inte huvudkontot och inte när Tyda körs utan inloggning. De kan ändras med
miljövariabler (se README). Utrymmet på disken kontrolleras för alla.
"""
import json
import os
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from .files import write_text
from .tasks import TaskError

GB = 1024 ** 3
MB = 1024 ** 2
IMPORT_MB = 500          # en zip-fil
FREE_GB = 5              # så mycket ska alltid vara ledigt på disken
AT_ONCE = 3              # läsningar och frågor som ett konto väntar på samtidigt
WHAT = {"pages": "sidor att läsa", "ai": "AI-frågor och omlästa rader", "imports": "importerade sidor"}


def _env(name: str, default: float) -> float:
    return float(os.environ.get(name) or default)


def body_limit(path: str) -> int:
    """Största anrop i byte. Räknas medan det tas emot, innan något skrivs till disk."""
    if path == "/api/import":
        return IMPORT_MB * MB
    if path in ("/api/transcribe", "/api/transcribe_line"):
        return 61 * MB   # bilden får vara 60 MB, se imaging.py
    if path.startswith("/api/reader/"):
        return 100 * MB
    return 10 * 1024 if path == "/api/login" else 10 * MB


def folder_size(dirs) -> int:
    total = 0
    for d in dirs:
        for f in d.glob("*"):
            try:
                total += f.stat().st_size
            except OSError:
                pass   # flyttad eller borttagen under räkningen
    return total


class Limits:
    def __init__(self, file: Path):
        self.file = file          # dagens förbrukning per konto, så att en omstart inte nollställer den
        self.lock = threading.Lock()
        self.active: dict[str, int] = {}
        self.day = {"pages": _env("HTR_MAX_PAGES_DAY", 100), "ai": _env("HTR_MAX_AI_DAY", 300),
                    "imports": _env("HTR_MAX_IMPORTS_DAY", 500)}
        self.waiting = _env("HTR_MAX_WAITING", 20)
        self.storage = _env("HTR_MAX_GB", 2) * GB

    def disk(self):
        folder = next(p for p in self.file.parents if p.exists())
        if shutil.disk_usage(folder).free < FREE_GB * GB:
            raise TaskError(507, "Disken på servern är nästan full. Säg till den som sköter tjänsten.")

    def spend(self, account: str, what: str, n: int = 1):
        """Räknar av från dagens gräns, eller 429 om den är nådd."""
        with self.lock:
            today = time.strftime("%Y-%m-%d")
            d = json.loads(self.file.read_text()) if self.file.exists() else {}
            if d.get("day") != today:
                d = {"day": today, "used": {}}
            used = d["used"].setdefault(account, {})
            if used.get(what, 0) + n > self.day[what]:
                raise TaskError(429, f"Dagens gräns är nådd ({self.day[what]:.0f} {WHAT[what]}). Fortsätt i morgon.")
            used[what] = used.get(what, 0) + n
            write_text(self.file, json.dumps(d))

    def room(self, used: int):
        if used >= self.storage:
            raise TaskError(507, f"Kontots utrymme är fullt ({self.storage / GB:g} GB). Ta bort någon granskning först.")

    @contextmanager
    def slot(self, account: str):
        """Den som väntar på ett svar upptar en av serverns trådar."""
        with self.lock:
            if self.active.get(account, 0) >= AT_ONCE:
                raise TaskError(429, "Du har redan flera läsningar eller frågor igång. Vänta tills någon är klar.")
            self.active[account] = self.active.get(account, 0) + 1
        try:
            yield
        finally:
            with self.lock:
                self.active[account] -= 1
                if not self.active[account]:
                    del self.active[account]
