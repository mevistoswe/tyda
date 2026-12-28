"""Lokalt REST-API + webbgränssnitt för transkribering av historisk svensk handskrift.

Start:  source env.sh && python -m htr.server  [--host 127.0.0.1] [--port 8090]
Allt körs lokalt. Uppladdade bilder och resultat sparas bara i data/sessions/ (olästa sidor i data/waiting/).

Webbdelen läser ingenting själv. Den lägger uppgifter i en kö (tasks.py) som läsaren (reader.py) tömmer:
inbyggd i samma process, eller med HTR_READER=external ett eget program som ansluter hit. I det senare
fallet behöver webbdelen varken torch, modeller eller grafikkort.

Textlager hålls isär i alla svar och exporter:
  diplomatic  – modellens utdata, ändras aldrig
  reviewed    – användarens granskade text (sparas separat, reviewed.json)
  modernized  – regelbaserad härledning, inte källtext

Finns det konton (accounts.py) krävs inloggning för allt utom själva webbsidan, och var och en ser bara sina
egna sidor. LoginGate avgör vem anropet gäller; _job_dir och _job_dirs är de enda vägarna till sidorna.
"""
import argparse
import asyncio
import hashlib
import hmac
import json
import os
import re
import shutil
import threading
import time
import unicodedata
import uuid
from contextvars import ContextVar
from pathlib import Path
from urllib.parse import quote, urlsplit

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import DATA, ROOT
from . import assist, importer, modes
from .accounts import LOGIN_DAYS, Account, AccountError, Accounts
from .export import rows_text, to_page_xml
from .files import write_text as _write_text
from .imaging import png, read_image
from .limits import Limits, body_limit, folder_size
from .modernize import describe_rules, modernize_lines
from .segment import crop_line
from .tasks import GAVE_UP, LANES, MAX_ATTEMPTS, Task, TaskError, TaskQueue

SESSIONS = DATA / "sessions"
WAITING = DATA / "waiting"   # uppladdade men ännu inte lästa sidor; flyttas till SESSIONS när de är lästa
EXTERNAL = os.environ.get("HTR_READER", "builtin") == "external"
READER_TOKEN = os.environ.get("HTR_READER_TOKEN", "")
JOB_RE = re.compile(r"^[0-9a-f]{32}$")

queue = TaskQueue()
_started, _start_lock = False, threading.Lock()


def start():
    """Lägger tillbaka väntande sidor i kön och startar den inbyggda läsaren. Körs en gång."""
    global _started
    with _start_lock:
        if _started:
            return
        load_waiting()
        if not EXTERNAL:
            from .reader import LocalClient, Reader   # torch laddas bara här
            queue.builtin = True
            Reader(LocalClient(queue)).start()
        _started = True


def _modes() -> list[dict]:
    if not EXTERNAL:
        return modes.available()
    # Läsaren vet vilka modeller den har. Har den inte hört av sig än visas alla lägen.
    return queue.info().get("modes") or [{"id": k, "label": label} for k, (label, _) in modes.MODES.items()]


def _check_mode(mode: str):
    """Okänt läge eller ej hämtad modell ger 422 direkt i stället för ett fel mitt i jobbet."""
    if mode not in modes.MODES:
        raise HTTPException(422, f"mode ∈ {{{', '.join(modes.MODES)}}}")
    if mode not in [m["id"] for m in _modes()]:
        raise HTTPException(422, f"modellen är inte hämtad: {', '.join(m.name for m in modes.MODES[mode][1])} "
                                 "(python3 -I scripts/download.py --service-only)")


app = FastAPI(title="Tyda – lokal HTR för svensk handskrift", version="1.0")


@app.exception_handler(TaskError)
def task_error(_: Request, e: TaskError):
    return JSONResponse({"detail": e.message}, status_code=e.code)


@app.exception_handler(AccountError)
def account_error(_: Request, e: AccountError):
    return JSONResponse({"detail": e.message}, status_code=e.code)


# --- Inloggning ---
accounts = Accounts()
limits = Limits(DATA / "usage.json")
USER: ContextVar[Account | None] = ContextVar("user", default=None)   # vem det pågående anropet gäller
COOKIE = "tyda_login"
WEB = ROOT / "web"
# Allt som inte står här kräver inloggning, även ändpunkter som tillkommer senare.
OPEN_PATHS = {"/", "/api/login"} | {f"/{f.relative_to(WEB).as_posix()}" for f in WEB.rglob("*") if f.is_file()}


def _is_open(path: str) -> bool:
    return path in OPEN_PATHS or path.startswith("/api/reader/")   # läsaren har en egen nyckel, se _reader_auth


class LoginGate:
    """Körs före alla ändpunkter: avvisar anrop från andra webbplatser och anrop utan giltig inloggning."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        req = Request(scope)
        # En annan webbplats som granskaren besöker får inte ladda upp eller ändra något härifrån. SameSite på
        # kakan räcker inte: den släpper igenom andra tjänster under samma domän.
        origin = req.headers.get("origin")
        if origin and req.method not in ("GET", "HEAD", "OPTIONS") and urlsplit(origin).netloc != req.headers.get("host"):
            return await JSONResponse({"detail": "anropet kom från en annan webbplats"}, 403)(scope, receive, send)
        limit, got = body_limit(scope["path"]), 0
        if scope["path"].startswith("/api/reader/") and not _reader_ok(req.headers.get("authorization", "")):
            limit = 10 * 1024   # FastAPI läser hela anropet innan nyckeln kontrolleras i _reader_auth
        too_big = f"för stort (max {limit // 1024 ** 2} MB)" if limit >= 1024 ** 2 else "för stort"
        if (req.headers.get("content-length") or "0").isdecimal() and int(req.headers.get("content-length") or 0) > limit:
            return await JSONResponse({"detail": too_big}, 413)(scope, receive, send)

        async def limited():
            nonlocal got
            message = await receive()
            got += len(message.get("body", b""))
            if got > limit:
                raise HTTPException(413, too_big)
            return message
        user = None
        if accounts.required():
            user = accounts.login_account(req.cookies.get(COOKIE, ""))
            if user is None and not _is_open(scope["path"]):
                return await JSONResponse({"detail": "inloggning krävs"}, 401)(scope, receive, send)

        async def private(message):
            if message["type"] == "http.response.start" and scope["path"].startswith("/api/"):
                # utan detta kan webbläsaren visa sidor ur sitt minne efter utloggning
                message["headers"] = [*message.get("headers", []), (b"cache-control", b"private, no-cache")]
            await send(message)
        before = USER.set(user)
        try:
            await self.app(scope, limited, private if user else send)
        finally:
            USER.reset(before)


app.add_middleware(LoginGate)

# Bara kända värdnamn godtas. Annars kan en webbsida granskaren besöker peka om sitt eget domännamn
# till 127.0.0.1 (DNS-ombindning) och läsa granskningarna. Bakom en omvänd proxy: HTR_ALLOWED_HOSTS.
ALLOWED_HOSTS = ["127.0.0.1", "localhost"] + [
    h.strip() for h in os.environ.get("HTR_ALLOWED_HOSTS", "").split(",") if h.strip()]
app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS, www_redirect=False)

SAVE_LOCK = threading.RLock()   # läs–ändra–skriv av en gransknings filer, ett anrop åt gången


def _limited() -> str | None:
    """Kontot som gränserna i limits.py gäller för. None: huvudkontot, eller ingen inloggning."""
    user = USER.get()
    return user.id if user and not user.main else None


def _check_room():
    limits.disk()
    if _limited():
        limits.room(folder_size(_job_dirs(waiting=True)))


def _spend_page():
    if _limited():
        if sum(d.parent == WAITING for d in _job_dirs(waiting=True)) >= limits.waiting:
            raise TaskError(429, f"Du har redan {limits.waiting:.0f} sidor som väntar eller inte kunde läsas.")
        limits.spend(_limited(), "pages")


def _run(kind: str, params: dict, images: list[bytes]) -> dict:
    """En uppgift som granskaren väntar på."""
    if not _limited():
        return queue.run(kind, params, images)
    with limits.slot(_limited()):
        limits.spend(_limited(), "ai")
        return queue.run(kind, params, images)


def _is_mine(d: Path) -> bool:
    """Utan inloggning: allt. Annars bara egna sidor. Sidor utan owner.txt är huvudkontots."""
    if not accounts.required():
        return True
    user, f = USER.get(), d / "owner.txt"
    if user is None:
        return False
    return (f.read_text() if f.exists() else "") == ("" if user.main else user.id)


def _job_dirs(waiting: bool = False) -> list[Path]:
    """Egna granskningars kataloger (waiting: även olästa sidors). Tom lista före den första uppladdningen."""
    with SAVE_LOCK:   # sidan får inte byta plats medan ägaren kontrolleras
        return [d for base in ([SESSIONS, WAITING] if waiting else [SESSIONS]) if base.is_dir()
                for d in base.iterdir() if d.is_dir() and JOB_RE.match(d.name) and _is_mine(d)]


def _attachment(name: str) -> dict:
    """Content-Disposition för alla filnamn. HTTP-huvuden klarar inte å/ä/ö som bokstav + accent (Mac)
    eller tankstreck, så namnet skickas procentkodat (RFC 6266) med en ASCII-variant som reserv."""
    name = unicodedata.normalize("NFC", name)
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    plain = re.sub(r'[^\w .()-]', "_", plain)
    return {"Content-Disposition": f"attachment; filename=\"{plain}\"; filename*=UTF-8''{quote(name, safe='')}"}


def _job_dir(job_id: str, waiting: bool = False) -> Path:
    """Sidans katalog om den är användarens egen. Någon annans sida ger samma svar som en som inte finns."""
    if not JOB_RE.match(job_id):
        raise HTTPException(400, "ogiltigt jobb-id")
    with SAVE_LOCK:
        for d in (SESSIONS / job_id, WAITING / job_id):
            if d.is_dir() and _is_mine(d):
                if d.parent == WAITING and not waiting:
                    raise HTTPException(409, "sidan är inte läst än")
                return d
    raise HTTPException(404, "jobbet finns inte")


def _version(d: Path) -> str:
    """Kontrollsumma av granskningens filer. Ändras när något sparats, t.ex. från en annan flik."""
    h = hashlib.sha256()
    for name in ("result.json", "reviewed.json", "line_status.json", "review_state.json"):
        data = (d / name).read_bytes() if (d / name).exists() else b""
        h.update(f"{name}:{len(data)}:".encode() + data)
    return h.hexdigest()[:16]


def _load_result(job_id: str) -> dict:
    d = _job_dir(job_id)
    result = json.loads((d / "result.json").read_text())
    reviewed = json.loads((d / "reviewed.json").read_text()) if (d / "reviewed.json").exists() else {}
    status = _line_status(d)
    for r in result["regions"]:
        for ln in r["lines"]:
            ln["reviewed"] = reviewed.get(ln["id"])
            st = status.get(ln["id"], {})
            ln["status"] = st.get("status", "none")
            ln["sure"] = st.get("sure", [])
            ln["special_script"] = bool(st.get("special_script"))
            ln["unclear"] = bool(st.get("unclear"))
    result["doc_context"] = _doc_context(d)
    result["folder"] = _folder(d)
    if "rows" not in result:  # jobb skapade före registerläget: en rad per textrad
        result["rows"] = [{"id": f"row{i + 1}", "page": r["page"], "layout": "text", "region": r["id"],
                           "lines": [ln["id"]]}
                          for i, (r, ln) in enumerate((r, ln) for r in result["regions"] for ln in r["lines"])]
    return result


DOC_CONTEXT_MAX = 1000


def _doc_context(d: Path) -> str:
    p = d / "context.txt"
    return p.read_text().strip() if p.exists() else ""


def _folder(d: Path) -> str:
    p = d / "folder.txt"
    return p.read_text().strip() if p.exists() else ""


def _clean_folder(name: str) -> str:
    return " ".join(name.replace("/", "-").split())[:80]


def _document(d: Path, result: dict) -> str:
    """Det AI-hjälpen får veta om dokumentet: filnamn + granskarens valfria uppgifter (typ, år, ort …)."""
    ctx = _doc_context(d)
    return result.get("filename", "") + (f"\nGranskarens uppgifter om dokumentet: {ctx}" if ctx else "")


# --- Sidor som väntar på att läsas ---
# data/waiting/<id>/: image.jpg (visning), upload (filen som den laddades upp; läsaren ser exakt den),
# task.json (inställningar och läge) samt folder.txt och context.txt. När sidan är läst skrivs result.json
# och hela katalogen byter plats till data/sessions/, så där finns aldrig en halvfärdig granskning.

def _save_state(task: Task):
    with SAVE_LOCK:
        f = WAITING / task.id / "task.json"
        if f.exists():   # annars borttagen under tiden
            _write_text(f, json.dumps({**json.loads(f.read_text()), "attempts": task.attempts, "state": task.state,
                                       "error": task.error and [task.error.code, task.error.message]},
                                      ensure_ascii=False))


def _move_to_sessions(d: Path):
    """Sista steget. Kan göras om efter ett avbrott: result.json på plats betyder att sidan är läst."""
    (d / "upload").unlink(missing_ok=True)
    (d / "task.json").unlink(missing_ok=True)
    SESSIONS.mkdir(parents=True, exist_ok=True)
    os.rename(d, SESSIONS / d.name)


def _page_done(job_id: str, result: dict):
    if not isinstance(result, dict) or not {"width", "height", "regions", "rows", "n_lines", "models"} <= result.keys():
        raise TaskError(422, "ofullständigt resultat från läsaren")
    with SAVE_LOCK:
        d = WAITING / job_id
        if not (d / "task.json").exists():
            return   # borttagen under läsningen
        t = json.loads((d / "task.json").read_text())
        result.update({"mode": t["params"]["mode"], "job_id": job_id, "filename": t["filename"], "created": t["created"]})
        _write_text(d / "result.json", json.dumps(result, ensure_ascii=False))
        _move_to_sessions(d)


def _page_task(d: Path, t: dict) -> Task:
    return Task("page", t["params"], [d / "upload"], id=d.name, attempts=t.get("attempts", 0),
                on_result=lambda result: _page_done(d.name, result), on_change=_save_state)


def load_waiting():
    """Efter en omstart: sidor som inte hann läsas läggs i kön igen, i samma ordning."""
    found = []
    for d in WAITING.glob("import-*"):   # avbruten import, se import_zip
        shutil.rmtree(d, ignore_errors=True)
    for d in WAITING.iterdir() if WAITING.is_dir() else []:
        if not JOB_RE.match(d.name):
            continue
        if (d / "result.json").exists():
            _move_to_sessions(d)
        elif (d / "task.json").exists():   # saknas den avbröts själva uppladdningen
            found.append((json.loads((d / "task.json").read_text()), d))
    for t, d in sorted(found, key=lambda x: x[0]["queued"]):
        task = _page_task(d, t)
        if t["state"] == "failed" or task.attempts >= MAX_ATTEMPTS:
            task.state, task.error = "failed", TaskError(*(t.get("error") or (500, GAVE_UP)))
            task.done.set()
        queue.add(task)


def _state(job_id: str) -> dict:
    """waiting | reading | failed | done"""
    _job_dir(job_id, waiting=True)
    task = queue.get(job_id)
    if task is None or task.state == "done":
        _job_dir(job_id)
        return {"job_id": job_id, "state": "done"}
    return {"job_id": job_id, "state": {"queued": "waiting", "running": "reading"}.get(task.state, task.state),
            "ahead": queue.ahead(task), "reader_online": queue.online("page"),
            "error": task.error.message if task.error else None}


@app.get("/api/health")
def health():
    start()
    info, m = queue.info(), modes.MODEL_DIR
    return {"status": "ok", "model": str(m.relative_to(ROOT)) if m.is_relative_to(ROOT) else str(m),
            "loaded": info.get("loaded", False), "device": info.get("device"),
            "modes": [m for m in _modes() if m["label"]],
            "reader": {"type": "external" if EXTERNAL else "builtin", "online": queue.online("page")},
            "idle_unload_s": info.get("idle_unload_s"), "modernization_rules": describe_rules(),
            "training_data": _training_counts()}


def _training_counts():
    sure = partial = pages = 0
    for d in _job_dirs():
        st = _line_status(d) if (d / "result.json").exists() and not (d / "import.xml").exists() else {}
        s_ = sum(v.get("status") == "sure" for v in st.values())
        p_ = sum(v.get("status") == "partial" for v in st.values())
        sure += s_; partial += p_; pages += bool(s_ or p_)
    return {"pages": pages, "sure_lines": sure, "partial_lines": partial}


@app.post("/api/transcribe")
def transcribe(file: UploadFile = File(...), mode: str = Form("fast"), two_page: str = Form("auto"),
               layout: str = Form("auto"), context: str = Form(""),
               folder: str = Form(""), wait: bool = Form(True)):
    """Hel sida/uppslag: segmentering + transkribering. mode: se modes.py (fast, lion, swe2, max, all, accurate).
    wait=true: svaret är den lästa sidan. wait=false: svarar 202 så fort sidan ligger i kön; följ den med
    /api/jobs/{id}/state. Är läsaren inte ansluten blir svaret alltid 202, och sidan läses när den är det.
    Vanlig def, inte async: då kör FastAPI den i en egen tråd och övriga anrop behöver inte vänta."""
    start()
    _check_mode(mode)
    if two_page not in ("auto", "always", "never") or layout not in ("auto", "text", "table"):
        raise HTTPException(422, "two_page ∈ {auto, always, never}, layout ∈ {auto, text, table}")
    _check_room()
    data = file.file.read()
    img = read_image(data)
    _spend_page()
    d = WAITING / uuid.uuid4().hex
    user = USER.get()
    d.mkdir(parents=True)
    t = {"params": {"mode": mode, "two_page": two_page, "layout": layout}, "queued": time.time(), "attempts": 0,
         "state": "queued", "filename": Path(file.filename or "bild").name, "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        if user and not user.main:
            _write_text(d / "owner.txt", user.id)
        img.save(d / "image.jpg", quality=92)
        (d / "upload").write_bytes(data)
        if context.strip():
            _write_text(d / "context.txt", context.strip()[:DOC_CONTEXT_MAX])
        if _clean_folder(folder):
            _write_text(d / "folder.txt", _clean_folder(folder))
        _write_text(d / "task.json", json.dumps(t, ensure_ascii=False))   # sist: nu är uppladdningen hel
    except OSError:
        shutil.rmtree(d, ignore_errors=True)
        raise
    task = queue.add(_page_task(d, t))
    if wait and _limited():
        with limits.slot(_limited()):
            return _wait_for(task, d)
    return _wait_for(task, d, wait)


def _wait_for(task: Task, d: Path, wait: bool = True):
    while wait and not task.done.wait(0.5):
        if queue.get(task.id) is None and not task.done.is_set() and not d.exists() and not (SESSIONS / d.name).exists():
            raise HTTPException(410, "sidan togs bort innan den var läst")
        if task.state == "queued" and not queue.online("page"):
            break
    if task.error:
        raise task.error
    return get_job(task.id) if task.state == "done" else JSONResponse(_state(task.id), status_code=202)


@app.get("/api/jobs/{job_id}/state")
def job_state(job_id: str):
    return _state(job_id)


@app.post("/api/jobs/{job_id}/retry")
def retry_job(job_id: str):
    """Läser en misslyckad sida igen. Bilden finns kvar, så den behöver inte laddas upp på nytt."""
    _job_dir(job_id, waiting=True)
    if queue.get(job_id) is None:
        _job_dir(job_id)
        raise HTTPException(409, "sidan är redan läst")
    _spend_page()
    queue.retry(job_id)
    return _state(job_id)


class DocContext(BaseModel):
    context: str = ""


@app.put("/api/jobs/{job_id}/context")
def put_context(job_id: str, req: DocContext):
    """Valfria uppgifter om dokumentet (typ, årtal, församling, anteckning). Används bara av AI-hjälpen."""
    d = _job_dir(job_id)
    t = req.context.strip()[:DOC_CONTEXT_MAX]
    if t:
        _write_text(d / "context.txt", t)
    else:
        (d / "context.txt").unlink(missing_ok=True)
    return {"context": t}


@app.post("/api/transcribe_line")
def transcribe_line(file: UploadFile = File(...), mode: str = Form("fast")):
    """En enda utskuren textrad (ingen segmentering)."""
    start()
    _check_mode(mode)
    img = read_image(file.file.read())
    ln = _run("line", {"mode": mode, "preset": mode, "batch_size": 1}, [png(img)])["line"]
    return {"diplomatic": ln["text"], "confidence": round(ln["confidence"], 3)}


_importing = threading.Semaphore(2)


@app.post("/api/import")
def import_zip(file: UploadFile = File(...), folder: str = Form("")):
    """Sidor från Transkribus, eScriptorium m.fl.: en zip med PAGE XML och bilder. Varje sida blir en granskning.
    Inget godkänns automatiskt och importerad text används inte som träningsdata. Originalet sparas i import.xml."""
    _check_room()
    if not _importing.acquire(blocking=False):
        raise HTTPException(429, "Flera importer pågår redan. Försök igen om en stund.")
    try:
        user, done, skipped, lost = USER.get(), [], [], 0
        name = _clean_folder(folder) or _clean_folder(Path(file.filename or "").stem)
        for page, xml, img, result in importer.read_zip(file.file):
            if xml is None:
                skipped.append({"file": page, "reason": result})
                continue
            try:
                _check_room()
                if _limited():
                    limits.spend(_limited(), "imports")
            except TaskError as e:   # sidorna som redan är klara behålls
                skipped.append({"file": page, "reason": e.message})
                break
            job_id = uuid.uuid4().hex
            d = WAITING / f"import-{job_id}"   # syns inte förrän allt är skrivet
            d.mkdir(parents=True)
            try:
                if user and not user.main:
                    _write_text(d / "owner.txt", user.id)
                img.save(d / "image.jpg", quality=92)
                (d / "import.xml").write_bytes(xml)
                if name:
                    _write_text(d / "folder.txt", name)
                result.update({"job_id": job_id, "created": time.strftime("%Y-%m-%d %H:%M:%S")})
                _write_text(d / "result.json", json.dumps(result, ensure_ascii=False))
                SESSIONS.mkdir(parents=True, exist_ok=True)
                os.rename(d, SESSIONS / job_id)
            except BaseException:
                shutil.rmtree(d, ignore_errors=True)
                raise
            done.append(job_id)
            lost += result["imported"]["lost"]
    finally:
        _importing.release()
    if not done and not skipped:
        raise HTTPException(422, "Zip-filen innehåller ingen PAGE XML. Välj PAGE XML och bilder vid exporten.")
    return {"imported": done, "skipped": skipped, "lost": lost, "folder": name if done else ""}


def _waiting_jobs() -> list[dict]:
    out = []
    for d in _job_dirs(waiting=True):
        if d.parent != WAITING:
            continue
        try:
            t, state = json.loads((d / "task.json").read_text()), _state(d.name)
        except (OSError, json.JSONDecodeError, HTTPException):
            continue   # uppladdning pågår, eller sidan blev klar nu
        if state["state"] != "done":
            out.append({**state, "filename": t["filename"], "created": t["created"], "changed": t["created"][:16],
                        "_t": t["queued"], "n_lines": 0, "sure": 0, "partial": 0, "unclear": 0, "edited": 0,
                        "context": _doc_context(d), "folder": _folder(d)})
    return out


@app.get("/api/jobs")
def list_jobs():
    """Alla sparade granskningar, senast ändrad först (för listan "Mina granskningar")."""
    start()
    out = _waiting_jobs()
    waiting = {j["job_id"] for j in out}
    for d in _job_dirs():
        if d.name in waiting or not (d / "result.json").exists():   # hann bli klar under listningen
            continue
        try:
            res = json.loads((d / "result.json").read_text())
        except (OSError, json.JSONDecodeError):
            continue
        ids = [ln["id"] for r in res["regions"] for ln in r["lines"]]
        st = _line_status(d)
        reviewed = json.loads((d / "reviewed.json").read_text()) if (d / "reviewed.json").exists() else {}
        changed = max((p.stat().st_mtime for p in (d / "line_status.json", d / "reviewed.json", d / "result.json",
                                                    d / "review_state.json") if p.exists()))
        verified = _verified(d)
        out.append({"job_id": d.name, "state": "done", "filename": res.get("filename", ""), "created": res.get("created", ""),
                    "changed": time.strftime("%Y-%m-%d %H:%M", time.localtime(changed)), "_t": changed,
                    "n_lines": len(ids),
                    "sure": len(ids) if verified else sum(st.get(i, {}).get("status") == "sure" for i in ids),
                    "partial": sum(st.get(i, {}).get("status") == "partial" for i in ids),
                    "unclear": sum(bool(st.get(i, {}).get("unclear")) for i in ids),
                    "edited": len(reviewed), "imported": res.get("imported", {}).get("from"), "context": _doc_context(d), "folder": _folder(d)})
    out.sort(key=lambda j: -j.pop("_t"))
    return out


class Folder(BaseModel):
    folder: str = ""


@app.put("/api/jobs/{job_id}/folder")
def put_folder(job_id: str, req: Folder):
    """Katalog för listan "Mina granskningar" (bara ett namn; filerna ligger kvar på samma ställe)."""
    d = _job_dir(job_id)
    name = _clean_folder(req.folder)
    if name:
        _write_text(d / "folder.txt", name)
    else:
        (d / "folder.txt").unlink(missing_ok=True)
    return {"folder": name}


FOLDERS = SESSIONS.parent / "folders.json"   # skapade kataloger (även tomma); övriga konton: folders-<id>.json


def _folders_file() -> Path:
    user = USER.get()
    return FOLDERS.with_name(f"folders-{user.id}.json") if user and not user.main else FOLDERS


def _made_folders() -> list[str]:
    f = _folders_file()
    return json.loads(f.read_text()) if f.exists() else []


def _folders() -> list[str]:
    made = _made_folders()
    used = {_folder(d) for d in _job_dirs(waiting=True)}
    return sorted({f for f in [*made, *used] if f}, key=str.lower)


@app.get("/api/folders")
def list_folders():
    return _folders()


@app.post("/api/folders")
def create_folder(req: Folder):
    name = _clean_folder(req.folder)
    if not name:
        raise HTTPException(422, "tomt katalognamn")
    with SAVE_LOCK:
        made = _made_folders()
        if name not in made:
            FOLDERS.parent.mkdir(parents=True, exist_ok=True)
            _write_text(_folders_file(), json.dumps(sorted(made + [name], key=str.lower), ensure_ascii=False))
    return _folders()


@app.delete("/api/folders/{name}")
def delete_folder(name: str):
    """Tar bort en tom katalog. Kataloger med granskningar tas inte bort."""
    if any(_folder(d) == name for d in _job_dirs(waiting=True)):
        raise HTTPException(409, "katalogen innehåller granskningar; flytta eller ta bort dem först")
    with SAVE_LOCK:
        made = _made_folders()
        _write_text(_folders_file(), json.dumps([f for f in made if f != name], ensure_ascii=False))
    return _folders()


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    """Flyttar granskningen till data/sessions_deleted/ (papperskorg; töms för hand)."""
    trash = SESSIONS.parent / "sessions_deleted"
    with SAVE_LOCK:   # inte samtidigt som sidan blir färdigläst och flyttas
        d = _job_dir(job_id, waiting=True)
        trash.mkdir(exist_ok=True)
        shutil.move(str(d), str(trash / f"{job_id}"))
    queue.cancel(job_id)
    return {"deleted": job_id}


@app.get("/api/jobs/{job_id}/thumb")
def get_thumb(job_id: str):
    d = _job_dir(job_id, waiting=True)
    t = d / "thumb.jpg"
    if not t.exists():
        with Image.open(d / "image.jpg") as img:
            img.thumbnail((360, 360))
            img.convert("RGB").save(t, quality=80)
    return FileResponse(t, media_type="image/jpeg")


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with SAVE_LOCK:   # innehållet och versionen måste höra ihop
        return {**_load_result(job_id), "version": _version(_job_dir(job_id))}


@app.get("/api/jobs/{job_id}/image")
def get_image(job_id: str):
    return FileResponse(_job_dir(job_id) / "image.jpg", media_type="image/jpeg")


class LineStatus(BaseModel):
    status: str = "none"            # none | sure (hela raden säker) | partial (bara vissa ord)
    sure: list[int] = []            # index (0-baserat) för säkra ord i radens aktuella text
    special_script: bool = False    # avvikande skrift (kanslistil, fraktur, prydnadsstil) – sätts manuellt
    text: str | None = None         # texten som granskaren såg och godkände
    unclear: bool = False           # granskad men svårtolkad: hoppas över av "nästa tveksamma", påverkar inte träning


class Review(BaseModel):
    lines: dict[str, str]   # rad-id → granskad text
    status: dict[str, LineStatus] = {}
    verified: bool | None = None   # äldre: True = alla rader säkra
    version: str | None = None     # versionen som granskaren utgick från; utelämnad = ingen konfliktkontroll


@app.put("/api/jobs/{job_id}/review")
def save_review(job_id: str, review: Review):
    """Sparar granskad text separat; den diplomatiska maskintexten rörs aldrig."""
    d = _job_dir(job_id)
    with SAVE_LOCK:
        result = json.loads((d / "result.json").read_text())
        valid = {ln["id"]: ln["diplomatic"] for r in result["regions"] for ln in r["lines"]}
        unknown = set(review.lines) - set(valid)
        if unknown:
            raise HTTPException(422, f"okända rad-id: {sorted(unknown)[:5]}")
        # Spara bara rader som faktiskt skiljer sig från maskintexten
        reviewed = {k: v for k, v in review.lines.items() if v != valid[k]}
        bad = set(review.status) - set(valid)
        if bad:
            raise HTTPException(422, f"okända rad-id i status: {sorted(bad)[:5]}")
        status = {}
        for k, st in review.status.items():
            if st.status not in ("none", "sure", "partial"):
                raise HTTPException(422, f"ogiltig status för {k}")
            # Godkännandet gäller texten granskaren såg. Har maskintexten bytts sedan dess (omritad rad,
            # gammal flik) sparas den godkända texten som granskad i stället för att följa med till den nya.
            if st.status != "none" and st.text is not None and k not in review.lines and st.text != valid[k]:
                reviewed[k] = st.text
            n_words = len(reviewed.get(k, valid[k]).split())
            sure = sorted({i for i in st.sure if 0 <= i < n_words})
            if st.status == "partial" and not sure:
                st.status = "none"
            entry = {"status": st.status}
            if st.status == "partial":
                entry["sure"] = sure
            if st.special_script:
                entry["special_script"] = True
            if st.unclear:
                entry["unclear"] = True
            if entry != {"status": "none"}:
                status[k] = entry
        if review.verified:   # äldre klienter: hela sidan säker
            status = {k: {**status.get(k, {}), "status": "sure"} for k in valid}
        old = json.loads((d / "reviewed.json").read_text()) if (d / "reviewed.json").exists() else {}
        # Samma innehåll som redan är sparat är ingen konflikt (t.ex. nytt försök efter ett tappat svar).
        if review.version is not None and review.version != _version(d) \
                and (reviewed, status) != (old, _line_status(d)):
            raise HTTPException(409, "granskningen har ändrats sedan den öppnades, t.ex. i en annan flik")
        # Text och status ligger i två filer. Ta först bort status för rader vars text ändras, så att ett
        # avbrott mellan skrivningarna aldrig ger ny text ett gammalt godkännande.
        _split_page_approval(d)
        kept = {k: v for k, v in status.items() if reviewed.get(k, valid[k]) == old.get(k, valid[k])}
        _write_text(d / "line_status.json", json.dumps(kept, ensure_ascii=False, indent=1))
        _write_text(d / "reviewed.json", json.dumps(reviewed, ensure_ascii=False, indent=1))
        if status != kept:
            _write_text(d / "line_status.json", json.dumps(status, ensure_ascii=False, indent=1))
        n_sure = sum(v["status"] == "sure" for v in status.values())
        n_part = sum(v["status"] == "partial" for v in status.values())
        return {"saved": len(reviewed), "sure_lines": n_sure, "partial_lines": n_part, "total_lines": len(valid),
                "version": _version(d)}


def _line_status(d: Path) -> dict:
    f = d / "line_status.json"
    st = json.loads(f.read_text()) if f.exists() else {}
    if _verified(d):   # äldre sidmarkering → alla rader säkra
        res = json.loads((d / "result.json").read_text())
        for r in res["regions"]:
            for ln in r["lines"]:
                st.setdefault(ln["id"], {})["status"] = "sure"
    return st


def _verified(d: Path) -> bool:
    f = d / "review_state.json"
    return bool(f.exists() and json.loads(f.read_text()).get("verified"))


def _split_page_approval(d: Path):
    """Äldre sidmarkering (hela sidan säker) → en status per rad, så att enskilda rader kan återkallas."""
    if _verified(d):
        _write_text(d / "line_status.json", json.dumps(_line_status(d), ensure_ascii=False, indent=1))
        _write_text(d / "review_state.json", json.dumps({"verified": False}))


@app.get("/api/jobs/{job_id}/export")
def export(job_id: str, format: str = "txt", layer: str = "reviewed"):
    """format: txt | json | pagexml.  layer: diplomatic | reviewed | modernized.

    'reviewed' = granskad text där den finns, annars maskintext.
    'modernized' = regelbaserad modernisering av 'reviewed' (bara txt).
    """
    if layer not in ("diplomatic", "reviewed", "modernized") or format not in ("txt", "json", "pagexml"):
        raise HTTPException(422, "ogiltigt format eller lager")
    result = _load_result(job_id)
    stem = Path(result["filename"]).stem
    if format == "json":
        return Response(json.dumps(result, ensure_ascii=False, indent=1), media_type="application/json",
                        headers=_attachment(f"{stem}.json"))
    if format == "pagexml":
        if layer == "modernized":
            raise HTTPException(422, "PAGE XML innehåller bara källnära text (diplomatic/reviewed)")
        xml = to_page_xml(result, result["filename"], layer=layer)
        return Response(xml, media_type="application/xml",
                        headers=_attachment(f"{stem}.{layer}.xml"))
    texts = rows_text(result["regions"], result["rows"], "diplomatic" if layer == "diplomatic" else "reviewed")
    origin = result.get("imported")
    if layer == "modernized":
        header = ("# MODERNISERAD TEXT – regelbaserad härledning, INTE källtext.\n"
                  "# Kontrollera alltid mot den diplomatiska transkriberingen.\n\n")
        body = texts["modernized"]
    elif origin:
        header = (f"# Text importerad från {origin['from']}"
                  f"{', med ändringar gjorda i Tyda' if layer == 'reviewed' else ''}.\n"
                  "# Registerrader: fält åtskilda med tab.\n\n")
        body = texts["diplomatic" if layer == "diplomatic" else "reviewed"]
    else:
        header = (f"# {'GRANSKAD' if layer == 'reviewed' else 'MASKINTRANSKRIBERAD (ogranskad)'} "
                  f"diplomatisk text. Modell: {result['models']['recognizer']}\n"
                  "# Registerrader: fält åtskilda med tab.\n\n")
        body = texts["diplomatic" if layer == "diplomatic" else "reviewed"]
    return PlainTextResponse(header + body, headers=_attachment(f"{stem}.{layer}.txt"))


class RenderRequest(BaseModel):
    regions: list[dict]
    rows: list[dict]


@app.post("/api/render")
def render(req: RenderRequest):
    """Text i läsordning för aktuellt (ev. ogranskat) tillstånd – samma kod som exporten."""
    t = rows_text(req.regions, req.rows, "reviewed")
    return {"text": t["reviewed"], "modernized": t["modernized"]}


class ModernizeRequest(BaseModel):
    lines: list[str]


@app.post("/api/modernize")
def modernize(req: ModernizeRequest):
    return {"modernized": modernize_lines(req.lines), "note": "regelbaserad, inte källtext"}


class AskRequest(BaseModel):
    line_id: str
    question: str
    text: str = ""                       # granskarens nuvarande (ev. osparade) text för raden
    context_before: list[str] = []
    context_after: list[str] = []
    history: list[dict] = []
    reviewed_rows: list[str] = []        # sidans granskade rader ("rad N: text"), som sammanhang
    page_rows: list[str] = []            # valfritt: hela sidan, märkt [granskad]/[maskin]


@app.post("/api/jobs/{job_id}/ask")
def ask(job_id: str, req: AskRequest):
    """Fråga den lokala bildspråkmodellen om en rad. Svaret är ett förslag och sparas inte."""
    d = _job_dir(job_id)
    result = json.loads((d / "result.json").read_text())
    ln = next((l for r in result["regions"] for l in r["lines"] if l["id"] == req.line_id), None)
    if ln is None:
        raise HTTPException(404, "raden finns inte")
    if not req.question.strip():
        raise HTTPException(422, "tom fråga")
    with Image.open(d / "image.jpg") as img:
        rgb = img.convert("RGB")
        crop = crop_line(rgb, ln["polygon"], pad=12)
        wide = assist.context_crop(rgb, ln["bbox"])
    alts = ln.get("alternatives") or [{"text": ln["diplomatic"], "confidence": ln["confidence"]}]
    start()
    return _run("ask", {
        "question": req.question, "reading": req.text or ln["diplomatic"], "alternatives": alts,
        "context_before": [t[:300] for t in req.context_before[-4:]],
        "context_after": [t[:300] for t in req.context_after[:4]], "document": _document(d, result),
        "history": req.history, "reviewed_rows": [t[:500] for t in req.reviewed_rows[:400]],
        "page_rows": [t[:500] for t in req.page_rows[:400]]}, [png(crop), png(wide)])


class PolygonRequest(BaseModel):
    polygon: list[list[float]]


@app.put("/api/jobs/{job_id}/lines/{line_id}/polygon")
def set_polygon(job_id: str, line_id: str, req: PolygonRequest):
    """Granskaren har ändrat en rads kontur (t.ex. dragit ut änden över ett avklippt ord).
    Raden läses om med samma läge som jobbet; bara den raden ändras. Den nya maskinläsningen
    ersätter diplomatic (det är fortfarande maskinens läsning, nu av rätt utsnitt); den gamla
    konturen och läsningen sparas i ln["history"]."""
    d = _job_dir(job_id)
    result = json.loads((d / "result.json").read_text())
    ln = next((l for r in result["regions"] for l in r["lines"] if l["id"] == line_id), None)
    if ln is None:
        raise HTTPException(404, "raden finns inte")
    W, H = result.get("width"), result.get("height")
    pts = [(int(round(min(max(x, 0), W - 1))), int(round(min(max(y, 0), H - 1)))) for x, y in req.polygon][:2000]
    if len(pts) < 3:
        raise HTTPException(422, "konturen behöver minst tre punkter")
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    if max(xs) - min(xs) < 8 or max(ys) - min(ys) < 4:
        raise HTTPException(422, "konturen är för liten")
    with Image.open(d / "image.jpg") as img:
        crop = crop_line(img.convert("RGB"), pts, 4)
    start()
    mode = result["mode"] if result.get("mode") in modes.MODES else "fast"
    _check_mode(mode)
    read = _run("line", {"mode": mode, "preset": "fast", "batch_size": 1}, [png(crop)])
    dd = read["line"]
    with SAVE_LOCK:
        # Läs om filerna: granskaren kan ha sparat medan raden lästes
        version_before = _version(d)
        result = json.loads((d / "result.json").read_text())
        ln = next(l for r in result["regions"] for l in r["lines"] if l["id"] == line_id)
        reviewed = json.loads((d / "reviewed.json").read_text()) if (d / "reviewed.json").exists() else {}
        status = _line_status(d)
        approval_reset = False
        if line_id not in reviewed and status.get(line_id, {}).get("status", "none") != "none":
            # Godkännandet gällde den gamla maskinläsningen. Den nya har ingen granskat, så den får inte
            # bli träningsdata. Text som granskaren själv skrivit behåller sin status.
            status[line_id] = {k: v for k, v in status[line_id].items() if k not in ("status", "sure")} | {"status": "none"}
            approval_reset = True
            _split_page_approval(d)
            _write_text(d / "line_status.json", json.dumps(status, ensure_ascii=False, indent=1))
        ln.setdefault("history", []).append({k: ln.get(k) for k in ("polygon", "bbox", "diplomatic", "confidence")}
                                            | {"changed": time.strftime("%Y-%m-%d %H:%M:%S")})
        ln.update({"polygon": [list(p) for p in pts], "bbox": [min(xs), min(ys), max(xs), max(ys)],
                   "diplomatic": dd["text"], "confidence": round(dd["confidence"], 3), "words": dd["words"],
                   "edited_polygon": True})
        if ln["history"][-1]["confidence"] is None:   # importerad rad: den importerade texten kan fortfarande väljas
            ln["source"] = dd.get("source", "tyda")
            ln["alternatives"] = [*read["alternatives"],
                                  {"model": "import", "text": ln["history"][-1]["diplomatic"], "confidence": None}]
        elif read["alternatives"]:   # flera modeller
            ln["source"] = dd.get("source", ln.get("source"))
            ln["alternatives"] = read["alternatives"]
        _write_text(d / "result.json", json.dumps(result, ensure_ascii=False))
        version = _version(d)
    (d / "thumb.jpg").unlink(missing_ok=True)
    return {"line_id": line_id, "diplomatic": ln["diplomatic"], "confidence": ln["confidence"],
            "approval_reset": approval_reset, "version_before": version_before, "version": version}


class Reread(BaseModel):
    mode: str = "fast"


@app.post("/api/jobs/{job_id}/reread")
def reread(job_id: str, req: Reread):
    """Låter Tyda läsa raderna på en importerad sida. Läsningarna läggs bredvid den importerade texten som
    förslag; varken texten eller granskningen ändras."""
    d = _job_dir(job_id)
    result = json.loads((d / "result.json").read_text())
    if not result.get("imported"):
        raise HTTPException(409, "gäller bara importerade sidor")
    start()
    _check_mode(req.mode)
    lines = {ln["id"]: ln["polygon"] for r in result["regions"] for ln in r["lines"] if ln["confidence"] is None}
    if not lines:
        raise HTTPException(409, "alla rader är redan lästa av Tyda")
    with Image.open(d / "image.jpg") as img:
        rgb = img.convert("RGB")
        crops = [png(crop_line(rgb, [tuple(p) for p in poly], 4)) for poly in lines.values()]
    read = dict(zip(lines, _run("lines", {"mode": req.mode}, crops)["lines"], strict=True))
    with SAVE_LOCK:
        version_before = _version(d)
        result = json.loads((d / "result.json").read_text())
        differ = 0
        for r in result["regions"]:
            for ln in r["lines"]:
                if ln["id"] in read and ln["polygon"] == lines[ln["id"]]:   # annars omritad under tiden
                    ln["alternatives"] = read[ln["id"]]
                    differ += all(a["text"].split() != ln["diplomatic"].split() for a in ln["alternatives"])
        _write_text(d / "result.json", json.dumps(result, ensure_ascii=False))
        return {"lines": len(read), "differ": differ, "version_before": version_before, "version": _version(d)}


class CompareRequest(BaseModel):
    line_id: str
    candidates: list[str]
    runs: int = 3
    context_before: list[str] = []
    context_after: list[str] = []
    same_hand: bool = False          # tillval: övriga fält i raden + andra rader med samma ord


_WORD = re.compile(r"[^\W\d_]+")


def _same_hand_examples(result: dict, line_id: str, candidates: list[str], limit: int = 3):
    """Andra rader på sidan som innehåller något av orden där kandidaterna skiljer sig.
    Granskade rader först; deras text är pålitligare än maskinens."""
    sets = [{w.lower() for w in _WORD.findall(c)} for c in candidates]
    differing = (set.union(*sets) - set.intersection(*sets)) if sets else set()
    differing = {w for w in differing if len(w) >= 2}
    if not differing:
        return [], []
    found = []
    for r in result["regions"]:
        for ln in r["lines"]:
            if ln["id"] == line_id:
                continue
            reviewed = ln.get("reviewed") is not None or ln.get("status", "none") != "none"
            text = ln.get("reviewed") or ln["diplomatic"]
            hit = differing & {w.lower() for w in _WORD.findall(text)}
            if hit:
                found.append((not reviewed, ln, text, sorted(hit)))
    found.sort(key=lambda t: t[0])
    return sorted(differing), found[:limit]


def _word_stats(result: dict, line_id: str, words: list[str], examples: int = 3) -> list[dict]:
    """Räknat av koden (inte av AI:n): på vilka rader på sidan förekommer varje omtvistat ord?
    Radnummer = samma som i granskningsvyn. Granskad text används där den finns."""
    byid = {l["id"]: l for r in result["regions"] for l in r["lines"]}
    rows = []
    for k, row in enumerate(result["rows"], 1):
        if line_id in row["lines"]:
            continue
        text = " | ".join((byid[i].get("reviewed") or byid[i]["diplomatic"]) for i in row["lines"])
        rows.append((k, text, {w.lower() for w in _WORD.findall(text)}))
    out = []
    for w in words:
        hits = [(k, t) for k, t, ws in rows if w in ws]
        out.append({"word": w, "rows": len(hits), "examples": [f"rad {k}: {t[:80]}" for k, t in hits[:examples]]})
    return out


@app.post("/api/jobs/{job_id}/compare")
def compare(job_id: str, req: CompareRequest):
    """Neutral prövning: kandidatläsningar i slumpad ordning, utan samtal och utan avsändare."""
    d = _job_dir(job_id)
    result = _load_result(job_id)
    ln = next((l for r in result["regions"] for l in r["lines"] if l["id"] == req.line_id), None)
    if ln is None:
        raise HTTPException(404, "raden finns inte")
    with Image.open(d / "image.jpg") as img:
        rgb = img.convert("RGB")
        crop = crop_line(rgb, ln["polygon"], pad=12)
        wide = assist.context_crop(rgb, ln["bbox"])
        cands = [c[:300] for c in req.candidates]
        row_fields, examples, words, stats = [], [], [], []
        if req.same_hand:
            byid = {l["id"]: l for r in result["regions"] for l in r["lines"]}
            row = next((rw for rw in result["rows"] if req.line_id in rw["lines"]), None)
            row_fields = [(byid[i].get("reviewed") or byid[i]["diplomatic"]) for i in (row["lines"] if row else [])
                          if i != req.line_id]
            words, hits = _same_hand_examples(result, req.line_id, cands)
            stats = _word_stats(result, req.line_id, words)
            examples = [{"image": crop_line(rgb, e["polygon"], pad=8),
                         "label": f"{'granskad' if not unrev else 'maskinläst, kan vara fel'}: \"{text}\" "
                                  f"(innehåller {', '.join(hit)})"} for unrev, e, text, hit in hits]
    start()
    out = _run("compare", {
        "candidates": cands, "document": _document(d, result), "runs": max(1, min(req.runs, 5)),
        "context_before": [t[:300] for t in req.context_before[-3:]],
        "context_after": [t[:300] for t in req.context_after[:3]], "row_fields": [t[:200] for t in row_fields],
        "word_stats": stats, "example_labels": [e["label"] for e in examples]},
        [png(crop), png(wide), *(png(e["image"]) for e in examples)])
    out["same_hand"] = {"words": words, "examples": [e["label"] for e in examples], "row_fields": row_fields,
                        "word_stats": stats}
    return out


class ModernBlock(BaseModel):
    title: str
    kind: str                            # table | text
    lines: list[str]


class AiModernRequest(BaseModel):
    blocks: list[ModernBlock]


@app.get("/api/jobs/{job_id}/ai_modern")
def get_ai_modern(job_id: str):
    p = _job_dir(job_id) / "ai_modern.json"
    return json.loads(p.read_text()) if p.exists() else {}


@app.post("/api/jobs/{job_id}/ai_modern")
def make_ai_modern(job_id: str, req: AiModernRequest):
    """AI-läsversion på modern svenska, ett avsnitt (sida/region) i taget. Sparas separat i
    ai_modern.json; rör aldrig diplomatic/reviewed. Siffror kontrolleras mot källtexten."""
    d = _job_dir(job_id)
    result = json.loads((d / "result.json").read_text())
    if not req.blocks or sum(len(b.lines) for b in req.blocks) > 2000:
        raise HTTPException(422, "inga eller för många rader")
    start()
    out = [_run("modern", {"title": b.title[:200], "kind": b.kind, "lines": [t[:1000] for t in b.lines],
                                "document": _document(d, result)}, []) for b in req.blocks]
    saved = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "model": out[-1]["model"],
             "note": "AI-tolkning på modern svenska – inte källtext",
             "source": [b.model_dump() for b in req.blocks], "blocks": [o["block"] for o in out]}
    _write_text(d / "ai_modern.json", json.dumps(saved, ensure_ascii=False, indent=1))
    return saved


# --- Konto ---

class Login(BaseModel):
    name: str
    password: str


class NewPassword(BaseModel):
    old: str
    new: str


def _logged_in(request: Request, account_id: str) -> JSONResponse:
    """Svar med en ny inloggningskaka. Webbläsarens tidigare inloggning slutar gälla."""
    token = accounts.open_login(account_id, replaces=request.cookies.get(COOKIE, ""))
    user = accounts.login_account(token)
    r = JSONResponse({"login": True, "name": user.name})
    r.set_cookie(COOKIE, token, max_age=LOGIN_DAYS * 86400, httponly=True, samesite="strict",
                 secure=request.url.scheme == "https")
    return r


@app.get("/api/me")
def me():
    user = USER.get()
    return {"login": accounts.required(), "name": user.name if user else None}


@app.post("/api/login")
def login(req: Login, request: Request):
    if not accounts.required():
        raise HTTPException(409, "inloggning används inte")
    return _logged_in(request, accounts.check(req.name, req.password))


@app.post("/api/logout")
def logout(request: Request):
    accounts.close_login(request.cookies.get(COOKIE, ""))
    r = JSONResponse({})
    r.delete_cookie(COOKIE)
    return r


@app.post("/api/password")
def change_password(req: NewPassword, request: Request):
    """Byter lösenord och loggar ut kontot överallt utom här."""
    user = USER.get()
    if user is None:
        raise HTTPException(409, "inloggning används inte")
    try:
        accounts.check(user.name, req.old)
    except AccountError as e:   # 401 betyder "logga in igen" för webbsidan
        raise AccountError(403, "fel nuvarande lösenord") if e.code == 401 else e
    accounts.set_password(user.name, req.new)
    return _logged_in(request, user.id)


# --- Läsaren på en annan dator (HTR_READER=external) ---

def _reader_ok(authorization: str) -> bool:
    return bool(EXTERNAL and READER_TOKEN) and hmac.compare_digest(authorization.encode(), f"Bearer {READER_TOKEN}".encode())


def _reader_auth(authorization: str = Header("")):
    if not EXTERNAL or not READER_TOKEN:
        raise HTTPException(404)
    if not _reader_ok(authorization):
        raise HTTPException(401, "fel nyckel (HTR_READER_TOKEN)")


class Claim(BaseModel):
    name: str
    kinds: list[str]
    info: dict = {}


class Beat(BaseModel):
    name: str


class TaskResult(BaseModel):
    result: dict


class TaskFailed(BaseModel):
    code: int
    message: str


CLAIM_WAIT_S = 25


@app.post("/api/reader/claim", dependencies=[Depends(_reader_auth)])
async def reader_claim(req: Claim, request: Request):
    """Nästa uppgift, eller null efter en stunds väntan. async: en väntande läsare ska inte uppta en tråd."""
    end = time.monotonic() + CLAIM_WAIT_S
    while not await request.is_disconnected():   # lämna inte ut något till en läsare som har lagt på
        queue.seen(req.name, req.kinds, req.info)
        t = queue.claim(req.kinds)
        if t:
            return {"task": {"id": t.id, "token": t.token, "kind": t.kind, "params": t.params, "n_images": len(t.images)}}
        if time.monotonic() > end:
            break
        await asyncio.sleep(0.3)
    return {"task": None}


@app.get("/api/reader/tasks/{task_id}/images/{n}", dependencies=[Depends(_reader_auth)])
def reader_image(task_id: str, n: int, x_task_token: str = Header("")):
    t = queue.held(task_id, x_task_token)
    if not 0 <= n < len(t.images):
        raise HTTPException(404)
    return Response(t.image(n), media_type="application/octet-stream")


@app.post("/api/reader/tasks/{task_id}/beat", dependencies=[Depends(_reader_auth)])
def reader_beat(task_id: str, req: Beat, x_task_token: str = Header("")):
    t = queue.held(task_id, x_task_token)
    queue.beat(task_id, x_task_token)
    queue.seen(req.name, next((k for k in LANES if t.kind in k), (t.kind,)))
    return {}


@app.post("/api/reader/tasks/{task_id}/result", dependencies=[Depends(_reader_auth)])
def reader_result(task_id: str, req: TaskResult, x_task_token: str = Header("")):
    queue.finish(task_id, x_task_token, req.result)
    return {}


@app.post("/api/reader/tasks/{task_id}/error", dependencies=[Depends(_reader_auth)])
def reader_error(task_id: str, req: TaskFailed, x_task_token: str = Header("")):
    queue.fail(task_id, x_task_token, req.code if 400 <= req.code < 600 else 500, req.message[:500])
    return {}


app.mount("/", StaticFiles(directory=WEB, html=True), name="web")


def main():
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 = bara den här datorn; en LAN-adress gör tjänsten nåbar i nätet (kräver konton)")
    ap.add_argument("--port", type=int, default=8090)
    a = ap.parse_args()
    ALLOWED_HOSTS.append(a.host)   # adressen man lyssnar på får också användas (0.0.0.0: ange HTR_ALLOWED_HOSTS)
    if EXTERNAL and len(READER_TOKEN) < 32:
        raise SystemExit("HTR_READER=external kräver HTR_READER_TOKEN med minst 32 tecken (se .env.example)")
    if (a.host not in ("127.0.0.1", "localhost", "::1") or os.environ.get("HTR_ALLOWED_HOSTS", "").strip()) \
            and not accounts.required() and os.environ.get("HTR_LOGIN") != "off":
        raise SystemExit("Tjänsten blir nåbar från andra datorer men har inga konton. Skapa ett först: "
                         "python -m htr.accounts add NAMN  (eller HTR_LOGIN=off om en proxy framför sköter inloggningen)")
    start()
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
