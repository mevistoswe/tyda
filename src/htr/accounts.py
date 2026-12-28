"""Konton och inloggning.

Konton skapas i terminalen av den som sköter tjänsten; det finns ingen öppen registrering:
  python -m htr.accounts add NAMN | list | password NAMN | rename NAMN NYTT | remove NAMN

Så länge inget konto finns fungerar Tyda utan inloggning, som på en egen dator. Från och med det första
kontot krävs inloggning. Det första är huvudkontot: det äger alla sidor som saknar owner.txt, alltså dem som
fanns innan. Övriga kontons sidor har kontots id i owner.txt.

data/accounts.json  konton med saltade lösenordssummor (scrypt)
data/logins.json    aktiva inloggningar; bara en kontrollsumma av kakan sparas, så filen går inte att logga in med
"""
import argparse
import base64
import fcntl
import getpass
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from . import DATA
from .files import write_text

LOGIN_DAYS = 30
MIN_PASSWORD, MAX_PASSWORD, MAX_NAME = 10, 200, 40
MAX_FAILS, FAIL_WINDOW_S = 10, 900        # så många fel per namn och kvart, sedan får man vänta
SCRYPT = {"n": 2 ** 15, "r": 8, "p": 3}   # cirka 32 MB och en bråkdels sekund per försök


class AccountError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code, self.message = code, message


@dataclass(frozen=True)
class Account:
    id: str
    name: str
    main: bool


def _clean(name: str) -> str:
    return " ".join(unicodedata.normalize("NFC", name).split())


def _key(name: str) -> str:
    """Så jämförs namn: utan skillnad på stora och små bokstäver."""
    return _clean(name).casefold()


def _scrypt(password: str, salt: bytes, params: dict) -> bytes:
    pw = unicodedata.normalize("NFC", password).encode()   # å som en eller två tecken ska ge samma lösenord
    return hashlib.scrypt(pw, salt=salt, dklen=32, maxmem=2 ** 27, **params)


def _hash(password: str) -> dict:
    if not MIN_PASSWORD <= len(password) <= MAX_PASSWORD:
        raise AccountError(422, f"lösenordet ska ha {MIN_PASSWORD}–{MAX_PASSWORD} tecken")
    salt = secrets.token_bytes(16)
    return {**SCRYPT, "salt": base64.b64encode(salt).decode(),
            "hash": base64.b64encode(_scrypt(password, salt, SCRYPT)).decode()}


def _matches(password: str, stored: dict) -> bool:
    got = _scrypt(password, base64.b64decode(stored["salt"]), {k: stored[k] for k in SCRYPT})
    return hmac.compare_digest(got, base64.b64decode(stored["hash"]))


_NOBODY = {**SCRYPT, "salt": base64.b64encode(bytes(16)).decode(), "hash": base64.b64encode(bytes(32)).decode()}


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Accounts:
    def __init__(self, folder: Path = DATA):
        self.file, self.logins = folder / "accounts.json", folder / "logins.json"
        self.seen = False                     # har inloggning krävts en gång öppnas tjänsten inte om filen försvinner
        self.fails: dict[str, list[float]] = {}
        self.fail_lock = threading.Lock()
        self.gate = threading.Semaphore(4)    # fler samtidiga försök avvisas; de får inte ta alla serverns trådar
        self.one = threading.Lock()           # ett försök räknas i taget (minne och processor)

    def required(self) -> bool:
        if os.environ.get("HTR_LOGIN") == "off":
            return False
        self.seen = self.seen or self.file.exists()
        return self.seen

    @contextmanager
    def _locked(self):
        """Terminalkommandot och tjänsten är olika program, så låset måste ligga på en fil."""
        self.file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.file.with_name(".accounts.lock"), "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def _load(self) -> dict:
        return json.loads(self.file.read_text()) if self.file.exists() else {}

    def _save(self, all_: dict):
        write_text(self.file, json.dumps(all_, ensure_ascii=False, indent=1), 0o600)

    def _find(self, all_: dict, name: str) -> str:
        i = next((i for i, a in all_.items() if _key(a["name"]) == _key(name)), None)
        if i is None:
            raise AccountError(404, f"kontot finns inte: {_clean(name)}")
        return i

    # --- hantering av konton ---
    def all(self) -> list[Account]:
        return [Account(i, a["name"], a["main"]) for i, a in self._load().items()]

    def _check_name(self, all_: dict, name: str, but: str = "") -> str:
        name = _clean(name)
        if not name or len(name) > MAX_NAME or not name.isprintable():
            raise AccountError(422, f"namnet ska ha 1–{MAX_NAME} tecken")
        if any(_key(a["name"]) == _key(name) for i, a in all_.items() if i != but):
            raise AccountError(409, f"kontot finns redan: {name}")
        return name

    def add(self, name: str, password: str) -> Account:
        pw = _hash(password)
        with self._locked():
            all_ = self._load()
            name, i = self._check_name(all_, name), secrets.token_hex(8)
            all_[i] = {"name": name, "main": not all_, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "password": pw}
            self._save(all_)
            return Account(i, name, all_[i]["main"])

    def set_password(self, name: str, password: str):
        """Alla inloggningar med det gamla lösenordet slutar gälla, se login_account."""
        pw = _hash(password)
        with self._locked():
            all_ = self._load()
            all_[self._find(all_, name)]["password"] = pw
            self._save(all_)

    def rename(self, name: str, new: str):
        with self._locked():
            all_ = self._load()
            i = self._find(all_, name)
            all_[i]["name"] = self._check_name(all_, new, but=i)
            self._save(all_)

    def remove(self, name: str) -> Account:
        with self._locked():
            all_ = self._load()
            i = self._find(all_, name)
            a = all_[i]
            if a["main"]:
                raise AccountError(409, "huvudkontot kan inte tas bort; det äger sidorna som fanns före inloggningen")
            del all_[i]
            self._save(all_)
            return Account(i, a["name"], False)

    # --- inloggning ---
    def check(self, name: str, password: str) -> str:
        """Kontots id om lösenordet stämmer. Okänt namn och fel lösenord ger samma svar och tar lika lång tid."""
        if len(password) > MAX_PASSWORD or len(name) > 4 * MAX_NAME:
            raise AccountError(401, "fel namn eller lösenord")
        key, busy = _key(name), AccountError(429, "För många försök. Vänta en stund och försök igen.")
        if not self.gate.acquire(blocking=False):
            raise busy
        try:
            with self.one:
                now = time.monotonic()
                with self.fail_lock:
                    self.fails = {k: t for k, v in self.fails.items() if (t := [x for x in v if now - x < FAIL_WINDOW_S])}
                    if len(self.fails.get(key, [])) >= MAX_FAILS:
                        raise busy
                all_ = self._load()
                i = next((i for i, a in all_.items() if _key(a["name"]) == key), None)
                ok = _matches(password, all_[i]["password"] if i else _NOBODY)
                with self.fail_lock:
                    if ok and i:
                        self.fails.pop(key, None)
                        return i
                    self.fails.setdefault(key, []).append(now)
                raise AccountError(401, "fel namn eller lösenord")
        finally:
            self.gate.release()

    def _load_logins(self) -> dict:
        d = json.loads(self.logins.read_text()) if self.logins.exists() else {}
        return {k: v for k, v in d.items() if v["until"] > time.time()}

    def _stamp(self, account: dict) -> str:
        return _digest(account["password"]["hash"])[:16]

    def open_login(self, account_id: str, replaces: str = "") -> str:
        """Ny inloggning; svaret är kakans värde. replaces: webbläsarens tidigare kaka, som slutar gälla."""
        token = secrets.token_urlsafe(32)
        with self._locked():
            a = self._load().get(account_id)
            if a is None:
                raise AccountError(401, "fel namn eller lösenord")
            logins = self._load_logins()
            logins.pop(_digest(replaces), None)
            logins[_digest(token)] = {"account": account_id, "stamp": self._stamp(a),
                                      "until": time.time() + LOGIN_DAYS * 86400}
            write_text(self.logins, json.dumps(logins), 0o600)
        return token

    def close_login(self, token: str):
        with self._locked():
            logins = self._load_logins()
            if logins.pop(_digest(token), None):
                write_text(self.logins, json.dumps(logins), 0o600)

    def login_account(self, token: str) -> Account | None:
        """Vem kakan tillhör. Borttaget konto eller bytt lösenord: ingen."""
        login = self._load_logins().get(_digest(token)) if token else None
        a = self._load().get(login["account"]) if login else None
        if a is None or login["stamp"] != self._stamp(a):
            return None
        return Account(login["account"], a["name"], a["main"])


def _ask_password() -> str:
    pw = getpass.getpass(f"Lösenord (minst {MIN_PASSWORD} tecken, tomt = skapa ett åt mig): ")
    if not pw:
        pw = secrets.token_urlsafe(12)
        print(f"Lösenord: {pw}\nDet visas bara nu. Det kan bytas på webbsidan efter inloggning.")
    elif getpass.getpass("Samma lösenord igen: ") != pw:
        raise AccountError(422, "lösenorden var olika")
    return pw


def main(argv: list[str] | None = None, accounts: Accounts | None = None):
    ap = argparse.ArgumentParser(prog="python -m htr.accounts", description="Konton i Tyda")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd, text in (("add", "nytt konto (det första blir huvudkonto och slår på inloggningen)"),
                      ("password", "nytt lösenord; loggar ut kontot överallt"), ("rename", "byt namn"),
                      ("remove", "ta bort kontot; sidorna ligger kvar på disken")):
        p = sub.add_parser(cmd, help=text)
        p.add_argument("name")
        if cmd == "rename":
            p.add_argument("new")
    sub.add_parser("list", help="visa konton")
    a, acc = ap.parse_args(argv), accounts or Accounts()
    try:
        if a.cmd == "list":
            for x in acc.all():
                print(f"{x.name}{'  (huvudkonto)' if x.main else ''}")
        elif a.cmd == "add":
            new = acc.add(a.name, _ask_password())
            print(f"Kontot {new.name} är skapat." + (" Det är huvudkontot, och inloggning krävs från och med nu."
                                                     if new.main else ""))
        elif a.cmd == "password":
            acc._find(acc._load(), a.name)   # fråga inte efter lösenord till ett konto som inte finns
            acc.set_password(a.name, _ask_password())
            print("Lösenordet är bytt.")
        elif a.cmd == "rename":
            acc.rename(a.name, a.new)
            print("Namnet är bytt.")
        else:
            gone = acc.remove(a.name)
            print(f"Kontot {gone.name} är borttaget. Sidorna ligger kvar i data/, märkta {gone.id} i owner.txt.")
    except AccountError as e:
        raise SystemExit(f"Fel: {e.message}")


if __name__ == "__main__":
    main()
