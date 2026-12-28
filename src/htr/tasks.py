"""Kön mellan webbdelen och läsaren.

Webbdelen lägger in uppgifter. Läsaren (den dator som har modellerna) hämtar dem, i samma process eller
över nätet, se reader.py. En hämtad uppgift är utlånad på tid: hör läsaren inte av sig går lånet ut och
uppgiften läggs tillbaka i kön.

Uppgifter:  page (hel sida)  line (en utskuren rad)  lines (alla rader på en importerad sida)  ask, compare, modern (AI-hjälpen)
"""
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

LEASE_S = 60          # så länge gäller ett lån utan livstecken
# Läsaren har en tråd per grupp: AI-frågor kan besvaras medan en sida läses.
LANES = (("line", "lines", "page"), ("ask", "compare", "modern"))
BEAT_S = 15           # så ofta hör läsaren av sig medan den arbetar
ONLINE_S = 45         # så länge räknas en läsare som ansluten efter senaste kontakten
MAX_ATTEMPTS = 3      # en uppgift som får läsaren att krascha ska inte kunna blockera kön
GAVE_UP = f"läsningen avbröts {MAX_ATTEMPTS} gånger"
OFFLINE = "Läsaren är inte ansluten just nu. Försök igen när datorn med modellerna är igång."


class TaskError(Exception):
    """Fel med HTTP-kod och en förklaring som kan visas för granskaren."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code, self.message = code, message


@dataclass(eq=False)
class Task:
    kind: str
    params: dict
    images: list[bytes | Path] = field(default_factory=list)
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    on_result: Callable[[dict], None] | None = None   # sparar resultatet; körs innan uppgiften räknas som klar
    on_change: Callable[["Task"], None] | None = None  # körs när uppgiften hämtats eller misslyckats
    state: str = "queued"                              # queued | running | done | failed
    attempts: int = 0
    token: str = ""                                    # nytt för varje lån: ett gammalt lån kan inte svara
    lease_until: float = 0.0
    result: dict | None = None
    error: TaskError | None = None
    done: threading.Event = field(default_factory=threading.Event)   # klar eller misslyckad

    def image(self, n: int) -> bytes:
        im = self.images[n]
        return im.read_bytes() if isinstance(im, Path) else im


class TaskQueue:
    def __init__(self):
        self.cond = threading.Condition()
        self.tasks: dict[str, Task] = {}   # i turordning
        self.readers: dict[str, dict] = {}
        self.closed = False                # den inbyggda läsaren slutar (proven)
        self.builtin = False               # läsaren finns i samma process och är alltid ansluten

    # --- webbdelen ---
    def add(self, task: Task) -> Task:
        with self.cond:
            self.tasks[task.id] = task
            self.cond.notify_all()
        return task

    def get(self, task_id: str) -> Task | None:
        self._expire()
        with self.cond:
            return self.tasks.get(task_id)

    def cancel(self, task_id: str):
        with self.cond:
            self.tasks.pop(task_id, None)

    def retry(self, task_id: str):
        with self.cond:
            t = self.tasks.pop(task_id, None)
            if t is None or t.state != "failed":
                if t is not None:
                    self.tasks[task_id] = t
                raise TaskError(409, "bara misslyckade läsningar kan köras om")
            t.state, t.attempts, t.error = "queued", 0, None
            t.done.clear()
            self.tasks[task_id] = t   # sist i kön
            self.cond.notify_all()
        if t.on_change:
            t.on_change(t)

    def ahead(self, task: Task) -> int:
        """Antal sidor som läses före den här."""
        with self.cond:
            n = 0
            for t in self.tasks.values():
                if t is task:
                    return n
                n += t.kind == task.kind and t.state in ("queued", "running")
        return 0

    def online(self, kind: str) -> bool:
        with self.cond:
            return self.builtin or any(kind in r["kinds"] and time.monotonic() - r["seen"] < ONLINE_S
                                       for r in self.readers.values())

    def info(self) -> dict:
        """Vad den senast hörda läsaren uppgett om sig själv (lägen, enhet). Tom om ingen hört av sig."""
        with self.cond:
            return max(self.readers.values(), key=lambda r: r["seen"])["info"] if self.readers else {}

    def run(self, kind: str, params: dict, images: list[bytes], timeout: float = 1800) -> dict:
        """Uppgift som granskaren väntar på. Den sparas inte: utan läsare blir det fel direkt."""
        task = self.add(Task(kind, params, images))
        end = time.monotonic() + timeout
        try:
            while not task.done.wait(0.5):
                self._expire()
                if task.state == "queued" and not self.online(kind):
                    raise TaskError(503, OFFLINE)
                if time.monotonic() > end:
                    raise TaskError(504, "läsaren svarade inte i tid")
        finally:
            self.cancel(task.id)
        if task.error:
            raise task.error
        return task.result

    # --- läsaren ---
    def seen(self, reader: str, kinds, info: dict | None = None):
        with self.cond:
            r = self.readers.setdefault(f"{reader}:{','.join(kinds)}", {"info": {}, "kinds": tuple(kinds)})
            r["seen"] = time.monotonic()
            if info is not None:
                r["info"] = info

    def claim(self, kinds, wait: float = 0) -> Task | None:
        """Nästa uppgift, eller None. Det granskaren sitter och väntar på går före hela sidor."""
        end = time.monotonic() + wait
        while True:
            self._expire()
            with self.cond:
                waiting = [t for t in self.tasks.values() if t.state == "queued" and t.kind in kinds]
                if waiting:
                    t = min(waiting, key=lambda t: t.kind == "page")
                    t.state, t.token = "running", secrets.token_urlsafe(16)
                    t.attempts += 1
                    t.lease_until = time.monotonic() + LEASE_S
                    break
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self.cond.wait(min(left, 5))
        if t.on_change:
            t.on_change(t)
        return t

    def held(self, task_id: str, token: str) -> Task:
        """Uppgiften om lånet fortfarande gäller; annars 409 (borttagen eller utlånad till någon annan)."""
        with self.cond:
            t = self.tasks.get(task_id)
            if t is None or t.state != "running" or not secrets.compare_digest(t.token.encode(), token.encode()):
                raise TaskError(409, "uppgiften är inte längre utlånad till den här läsaren")
            return t

    def beat(self, task_id: str, token: str):
        with self.cond:
            self.held(task_id, token).lease_until = time.monotonic() + LEASE_S

    def finish(self, task_id: str, token: str, result: dict):
        with self.cond:
            t = self.held(task_id, token)
            t.token, t.lease_until = "", float("inf")   # resultatet är mottaget: bara ett svar per uppgift
        try:
            if t.on_result:
                t.on_result(result)
        except Exception as e:
            self._fail(t, e if isinstance(e, TaskError) else TaskError(500, f"resultatet kunde inte sparas: {e}"))
            raise
        with self.cond:
            t.state, t.result = "done", result
            self.tasks.pop(t.id, None)
        t.done.set()

    def fail(self, task_id: str, token: str, code: int, message: str):
        with self.cond:
            t = self.held(task_id, token)
            t.token = ""
        self._fail(t, TaskError(code, message))

    def _fail(self, t: Task, error: TaskError):
        with self.cond:
            t.state, t.error = "failed", error
        if t.on_change:
            t.on_change(t)
        t.done.set()

    def _expire(self):
        """Lån som gått ut: tillbaka i kön, eller misslyckad efter för många försök."""
        dead = []
        with self.cond:
            for t in self.tasks.values():
                if t.state == "running" and time.monotonic() > t.lease_until:
                    t.token = ""
                    if t.attempts >= MAX_ATTEMPTS:
                        t.state = "failed"
                        dead.append(t)
                    else:
                        t.state = "queued"
                        self.cond.notify_all()
        for t in dead:
            self._fail(t, TaskError(500, GAVE_UP))
