"""Läsaren: den del av Tyda som har modellerna. Hämtar uppgifter ur kön (tasks.py) och lämnar tillbaka texten.

Körs på ett av två sätt:
  inbyggd   – i samma process som webbdelen (standard, inget att ställa in)
  fristående – python -m htr.reader --server https://tyda.example.se
               Läsaren ansluter utåt till webbdelen, så inga portar behöver öppnas på datorn med modellerna.
               Webbdelen startas med HTR_READER=external. Samma HTR_READER_TOKEN på båda sidor (.env).
"""
import argparse
import gc
import json
import logging
import os
import signal
import socket
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

import torch

from . import assist, modes
from .imaging import read_image
from .pipeline import HTRPipeline
from .recognizer import preset
from .tasks import BEAT_S, LANES, TaskError, TaskQueue

log = logging.getLogger("tyda.reader")
IDLE_UNLOAD_S = int(os.environ.get("HTR_IDLE_UNLOAD_S", 600))
# HTR_DEVICE=cpu: ingen GPU alls (uppmätt ~16 s per uppslag mot ~1,6 s på GPU, samma modell)
DEVICE = os.environ.get("HTR_DEVICE") or None


class ModelHolder:
    """Laddar pipelinen vid behov och frigör GPU-minnet efter en tids inaktivitet."""

    def __init__(self):
        self.lock = threading.Lock()   # ett GPU-jobb åt gången
        self.pipe = None
        self.last_used = 0.0
        threading.Thread(target=self._reaper, daemon=True).start()

    def run(self, fn):
        with self.lock:
            for attempt in (1, 2):
                try:
                    return self._run(fn)
                except torch.OutOfMemoryError:
                    pass   # städa utanför except: undantaget håller annars kvar modellerna i minnet
                self._release()   # även modeller från tidigare valda lägen
                if attempt == 1:
                    # Oftast AI-hjälpens språkmodell i Ollama som håller GPU-minnet: släpp den och försök igen.
                    assist.unload()
                    time.sleep(2)
        raise TaskError(503, "Grafikminnet räcker inte: ett annat program använder grafikkortet. "
                             "Försök igen om en stund eller välj ett läge med färre modeller.")

    def _release(self):
        self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _run(self, fn):
        if self.pipe is None:
            self.pipe = HTRPipeline(modes.MODEL_DIR, device=DEVICE)
        self.last_used = time.time()
        try:
            return fn(self.pipe)
        finally:
            self.last_used = time.time()

    def _reaper(self):
        while True:
            time.sleep(30)
            with self.lock:
                if self.pipe is not None and time.time() - self.last_used > IDLE_UNLOAD_S:
                    self._release()


holder = ModelHolder()


def info() -> dict:
    return {"modes": modes.available(), "device": DEVICE or ("cuda" if torch.cuda.is_available() else "cpu"),
            "loaded": holder.pipe is not None, "idle_unload_s": IDLE_UNLOAD_S}


def _models(mode: str):
    if mode not in modes.MODES or modes.missing(mode):
        raise TaskError(422, f"läget {mode} finns inte på datorn som läser")
    return modes.MODES[mode][1]


def execute(kind: str, p: dict, images: list[bytes]) -> dict:
    """Utför en uppgift. Svaret är ren JSON, så att det blir likadant inbyggt som över nätet."""
    imgs = [read_image(b) for b in images]
    if kind == "page":
        models, settings = _models(p["mode"]), preset(p["mode"], batch_size=16)
        out = holder.run(lambda pipe: pipe.transcribe(imgs[0], settings, two_page=p["two_page"],
                                                      layout=p["layout"], models=models))
    elif kind == "line":
        models, settings = _models(p["mode"]), preset(p["preset"], batch_size=p["batch_size"])
        det, alts, _ = holder.run(lambda pipe: pipe.recognize_crops(imgs, settings, models))
        out = {"line": det[0], "alternatives": alts[0]}
    elif kind == "lines":
        det, alts, used = holder.run(lambda pipe: pipe.recognize_crops(
            imgs, preset(p["mode"], batch_size=16), _models(p["mode"])))
        out = {"lines": [a or [{"model": used[0], "text": d["text"], "confidence": round(d["confidence"], 3)}]
                         for d, a in zip(det, alts)]}
    elif kind == "ask":
        out = assist.ask(imgs[0], wide=imgs[1], **p)
    elif kind == "compare":
        p = dict(p)
        labels = p.pop("example_labels")
        out = assist.compare(imgs[0], imgs[1], **p,
                             examples=[{"image": im, "label": t} for im, t in zip(imgs[2:], labels)])
    elif kind == "modern":
        out = {"block": assist.modernize_block(**p), "model": assist.LLM_MODEL}
    else:
        raise TaskError(422, f"okänd uppgift: {kind} (är läsaren av äldre version?)")
    return json.loads(json.dumps(out, ensure_ascii=False))


class LocalClient:
    """Kön i samma process."""
    poll_s = 5

    def __init__(self, queue: TaskQueue):
        self.queue = queue

    def claim(self, kinds):
        if self.queue.closed:
            raise SystemExit   # avslutar bara den här tråden
        self.queue.seen("inbyggd", kinds, info())
        t = self.queue.claim(kinds, self.poll_s)
        return t and {"id": t.id, "token": t.token, "kind": t.kind, "params": t.params, "n_images": len(t.images)}

    def image(self, task, n):
        return self.queue.held(task["id"], task["token"]).image(n)

    def beat(self, task):
        self.queue.beat(task["id"], task["token"])

    def finish(self, task, result):
        self.queue.finish(task["id"], task["token"], result)

    def fail(self, task, e: TaskError):
        self.queue.fail(task["id"], task["token"], e.code, e.message)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None   # nyckeln ska aldrig följa med till en annan adress


class HttpClient:
    """Kön på en annan dator. Alla anslutningar går utåt härifrån."""

    def __init__(self, server: str, token: str, name: str):
        u = urlsplit(server)
        if u.scheme != "https" and not (u.scheme == "http" and u.hostname in ("127.0.0.1", "localhost", "::1")):
            raise SystemExit("--server måste vara https:// (http:// tillåts bara till den egna datorn)")
        self.server, self.token, self.name = server.rstrip("/"), token, name
        self.opener = urllib.request.build_opener(_NoRedirect)

    def _call(self, path, body=None, task=None, timeout=60, tries=6):
        """tries: nätavbrott ska inte kasta bort en färdig läsning."""
        head = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"}
        if task:
            head["X-Task-Token"] = task["token"]
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
        for k in range(tries):
            try:
                with self.opener.open(urllib.request.Request(self.server + path, data, head), timeout=timeout) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code < 500 or k == tries - 1:
                    try:
                        detail = json.loads(e.read())["detail"]
                    except (ValueError, KeyError, TypeError):
                        detail = e.reason
                    raise TaskError(e.code, str(detail)) from e
            except OSError:   # även URLError och tidsgräns
                if k == tries - 1:
                    raise
            time.sleep(2 ** k)

    def claim(self, kinds):
        body = {"name": self.name, "kinds": list(kinds), "info": info()}
        return json.loads(self._call("/api/reader/claim", body, tries=1))["task"]

    def image(self, task, n):
        return self._call(f"/api/reader/tasks/{task['id']}/images/{n}", task=task)

    def beat(self, task):
        self._call(f"/api/reader/tasks/{task['id']}/beat", {"name": self.name}, task, timeout=10, tries=1)

    def finish(self, task, result):
        self._call(f"/api/reader/tasks/{task['id']}/result", {"result": result}, task)

    def fail(self, task, e: TaskError):
        self._call(f"/api/reader/tasks/{task['id']}/error", {"code": e.code, "message": e.message}, task)


class Reader:
    def __init__(self, client):
        self.client = client
        self.stopping = threading.Event()
        self.threads = [threading.Thread(target=self._lane, args=(k,), daemon=True, name=f"läsare-{k[0]}")
                        for k in LANES]

    def start(self):
        for t in self.threads:
            t.start()
        return self

    def _lane(self, kinds):
        connected = None
        while not self.stopping.is_set():
            try:
                task = self.client.claim(kinds)
                if connected is not True:
                    connected = True
                    log.info("ansluten, väntar på %s", "/".join(kinds))
                if task:
                    self._work(task)
            except Exception as e:   # tråden får aldrig dö: då slutar kön tömmas
                if connected is not False:
                    log.warning("ingen kontakt med webbdelen (%s), försöker igen", e)
                connected = False
                self.stopping.wait(5)

    def _work(self, task):
        t0, finished = time.monotonic(), threading.Event()

        def beats():
            while not finished.wait(BEAT_S):
                try:
                    self.client.beat(task)
                except Exception as e:
                    log.debug("livstecken: %s", e)
        threading.Thread(target=beats, daemon=True).start()
        try:
            # Kan bilden inte hämtas går lånet ut och uppgiften läggs tillbaka i kön
            images = [self.client.image(task, n) for n in range(task["n_images"])]
            try:
                result = execute(task["kind"], task["params"], images)
            except assist.AssistError as e:
                self.client.fail(task, TaskError(503, str(e)))
            except TaskError as e:
                self.client.fail(task, e)
            except Exception as e:
                log.exception("uppgiften %s misslyckades", task["kind"])
                self.client.fail(task, TaskError(500, f"läsningen misslyckades ({type(e).__name__})"))
            else:
                self.client.finish(task, result)
            log.info("%s klar på %.1f s", task["kind"], time.monotonic() - t0)
        except TaskError as e:
            log.warning("svaret togs inte emot: %s", e)   # t.ex. borttagen av granskaren under läsningen
        finally:
            finished.set()


def main():
    ap = argparse.ArgumentParser(description="Tydas läsare: hämtar sidor från webbdelen och läser dem här.")
    ap.add_argument("--server", default=os.environ.get("HTR_SERVER", "http://127.0.0.1:8090"))
    ap.add_argument("--name", default=socket.gethostname())
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    token = os.environ.get("HTR_READER_TOKEN", "")
    if not token:
        raise SystemExit("HTR_READER_TOKEN saknas (samma nyckel som webbdelen, i .env)")
    reader = Reader(HttpClient(a.server, token, a.name)).start()
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: reader.stopping.set())
    reader.stopping.wait()   # en påbörjad sida avbryts och läggs tillbaka i kön av webbdelen


if __name__ == "__main__":
    main()
