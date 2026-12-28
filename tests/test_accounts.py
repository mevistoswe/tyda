"""Inloggning och att var och en bara når sina egna sidor."""
import io
import json
import os
import re
import threading
import unittest
from contextlib import redirect_stdout
from unittest import mock

from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

import fake
import htr.accounts as acc
import htr.server as server
from htr.data import reviewed_lines
from test_server import BOX, Base, jpeg

PW = {"Anna": "annas lösenord", "Bo": "bosses lösenord", "Cia": "cias lösenord"}
FAST = {"n": 2 ** 4, "r": 8, "p": 1}


def client(name=None, base="http://127.0.0.1:8090"):
    c = TestClient(server.app, base_url=base)
    if name:
        r = c.post("/api/login", json={"name": name, "password": PW[name]})
        assert r.status_code == 200, r.text
    return c


class WithAccounts(Base):
    """En sida laddas upp innan det finns konton. Sedan skapas Anna (huvudkonto) och Bo."""

    def setUp(self):
        for name, value in (("SCRYPT", FAST), ("_NOBODY", {**acc._NOBODY, **FAST})):
            p = mock.patch.object(acc, name, value)
            p.start()
            self.addCleanup(p.stop)
        super().setUp()
        self.old = self.upload()
        self.c.post("/api/folders", json={"folder": "Annas gamla"})
        self.add("Anna")
        self.add("Bo")
        self.anna, self.bo = client("Anna"), client("Bo")

    def add(self, name):
        return server.accounts.add(name, PW[name])

    def up(self, c, **data):
        r = c.post("/api/transcribe", files={"file": ("sida.jpg", jpeg(), "image/jpeg")}, data=data)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()["job_id"]

    def ids(self, c):
        return {j["job_id"] for j in c.get("/api/jobs").json()}


class Closed(WithAccounts):
    def test_allt_utom_webbsidan_kraver_inloggning(self):
        checked = 0
        for route in server.app.routes:
            for method in getattr(route, "methods", None) or []:
                if route.path == "/api/login" or route.path.startswith("/api/reader/"):
                    continue
                path = re.sub(r"\{job_id\}", self.old, route.path)
                path = re.sub(r"\{\w+\}", "x", path)
                with self.subTest(method=method, path=path):
                    self.assertEqual(self.c.request(method, path).status_code, 401)
                checked += 1
        self.assertGreater(checked, 25)
        for path in ("/", "/app.js", "/style.css"):
            self.assertEqual(self.c.get(path).status_code, 200)
        self.assertEqual(self.c.get("/api/reader/tasks/x/images/0").status_code, 404)   # inte påslaget

    def test_kallkoden_erbjuds_fore_inloggning(self):
        """AGPL: alla som använder tjänsten över nätet ska erbjudas källkoden."""
        html = self.c.get("/").text
        login = html[html.index('id="login"'):html.index("</dialog>")]
        self.assertIn('class="about-btn"', login)
        self.assertIn("github.com/mevistoswe/tyda", html)

    def test_kakan_gar_inte_att_gissa_eller_lasa_ur_filen(self):
        for value in ("", "x", next(iter(json.loads(server.accounts.logins.read_text())))):
            self.assertEqual(self.c.get("/api/jobs", headers={"cookie": f"tyda_login={value}"}).status_code, 401)
        for f in (server.accounts.file, server.accounts.logins):
            self.assertEqual(f.stat().st_mode & 0o777, 0o600)
            self.assertNotIn(self.anna.cookies["tyda_login"], f.read_text())
            self.assertNotIn(PW["Anna"], f.read_text())

    def test_forsvunnen_kontofil_oppnar_inte_tjansten(self):
        server.accounts.file.unlink()
        self.assertEqual(self.c.get("/api/jobs").status_code, 401)
        self.assertEqual(self.anna.get("/api/jobs").status_code, 401)

    def test_trasig_kontofil_oppnar_inte_tjansten(self):
        server.accounts.file.write_text("{")
        c = TestClient(server.app, base_url="http://127.0.0.1:8090", raise_server_exceptions=False)
        self.assertEqual(c.get("/api/jobs", headers={"cookie": f"tyda_login={self.anna.cookies['tyda_login']}"}).status_code, 500)
        self.assertEqual(c.get("/api/jobs").status_code, 401)

    def test_annan_webbplats_avvisas(self):
        send = lambda c, origin: c.post("/api/folders", json={"folder": "x"}, headers={"origin": origin}).status_code
        for c in (self.anna, self.bo):
            self.assertEqual(send(c, "http://127.0.0.1:8090"), 200)
            for origin in ("https://ond.example", "http://127.0.0.1:9999", "null"):
                self.assertEqual(send(c, origin), 403, origin)


class Own(WithAccounts):
    def test_gamla_sidor_ar_huvudkontots(self):
        self.assertEqual(self.ids(self.anna), {self.old})
        self.assertEqual(self.anna.get("/api/folders").json(), ["Annas gamla"])
        self.assertEqual((self.ids(self.bo), self.bo.get("/api/folders").json()), (set(), []))

    def test_ingen_andpunkt_slapper_fram_nagon_annans_sida(self):
        a, b = self.up(self.anna), self.up(self.bo)
        self.assertEqual((self.ids(self.anna), self.ids(self.bo)), ({self.old, a}, {b}))
        bodies = {"context": {"context": "x"}, "folder": {"folder": "x"}, "review": {"lines": {}},
                  "polygon": {"polygon": BOX}, "ask": {"line_id": "r1l1", "question": "?"},
                  "compare": {"line_id": "r1l1", "candidates": ["a", "b"]},
                  "ai_modern": {"blocks": [{"title": "", "kind": "text", "lines": ["a"]}]}}
        files = lambda: {p.relative_to(server.SESSIONS): p.read_bytes() for p in server.SESSIONS.rglob("*") if p.is_file()}
        before, checked = files(), 0
        for route in server.app.routes:
            if not isinstance(route, APIRoute) or "{job_id}" not in route.path:
                continue
            for method in route.methods:
                for c, job in ((self.bo, a), (self.bo, self.old), (self.anna, b)):
                    path = route.path.replace("{job_id}", job).replace("{line_id}", "r1l1")
                    body = None if method in ("GET", "DELETE") else bodies.get(path.rsplit("/", 1)[-1], {})
                    with self.subTest(method=method, path=route.path):
                        self.assertEqual(c.request(method, path, json=body).status_code, 404)
                checked += 1
        self.assertGreaterEqual(checked, 14)
        self.assertEqual(files(), before)

    def test_vantande_sida_ar_ocksa_privat(self):
        fake.restart()
        with mock.patch.object(server, "EXTERNAL", True):   # ingen läsare ansluten
            r = self.bo.post("/api/transcribe", files={"file": ("sida.jpg", jpeg())}, data={"folder": "Bos"})
            job = r.json()["job_id"]
            self.assertEqual(r.status_code, 202)
            self.assertEqual((self.ids(self.bo), self.ids(self.anna)), ({job}, {self.old}))
            self.assertEqual(self.anna.get("/api/folders").json(), ["Annas gamla"])
            for method, tail in (("GET", ""), ("GET", "/state"), ("GET", "/thumb"), ("POST", "/retry"), ("DELETE", "")):
                self.assertEqual(self.anna.request(method, f"/api/jobs/{job}{tail}").status_code, 404, tail)
            self.assertEqual(self.bo.get(f"/api/jobs/{job}/state").json()["state"], "waiting")
        fake.restart()   # efter omstart läses den, och är fortfarande Bos
        self.bo.get("/api/health")
        t = server.queue.get(job)
        self.assertTrue(t is None or t.done.wait(10))
        self.assertEqual((self.ids(self.bo), self.ids(self.anna)), ({job}, {self.old}))

    def test_kataloger_ar_egna(self):
        self.bo.post("/api/folders", json={"folder": "Bos"})
        self.up(self.bo, folder="Mer")
        self.assertEqual(self.bo.get("/api/folders").json(), ["Bos", "Mer"])
        self.assertEqual(self.anna.delete("/api/folders/Bos").json(), ["Annas gamla"])
        self.assertEqual(self.anna.delete("/api/folders/Mer").status_code, 200)   # vet inte om att den används
        self.assertEqual(self.bo.get("/api/folders").json(), ["Bos", "Mer"])

    def test_andras_sidor_blir_inte_traningsdata(self):
        for c, job in ((self.anna, self.old), (self.bo, self.up(self.bo))):
            c.put(f"/api/jobs/{job}/review", json={"lines": {}, "status": {"r1l3": {"status": "sure"}}})
            self.assertEqual(c.get("/api/health").json()["training_data"]["sure_lines"], 1)
        self.assertEqual({x["page"] for x in reviewed_lines(server.SESSIONS)}, {self.old})

    def test_borttagen_sida_behaller_sin_agare(self):
        b = self.up(self.bo)
        self.assertEqual(self.bo.delete(f"/api/jobs/{b}").status_code, 200)
        self.assertTrue((server.SESSIONS.parent / "sessions_deleted" / b / "owner.txt").exists())

    def test_nytt_konto_med_gammalt_namn_arver_inget(self):
        self.up(self.bo)
        server.accounts.remove("Bo")
        self.assertEqual(self.bo.get("/api/jobs").status_code, 401)
        self.add("Bo")
        self.assertEqual(self.ids(client("Bo")), set())


class LoginLogout(WithAccounts):
    def try_(self, name, password, c=None):
        return (c or client()).post("/api/login", json={"name": name, "password": password}).status_code

    def test_inloggning(self):
        self.assertEqual(self.anna.get("/api/me").json(), {"login": True, "name": "Anna"})
        self.assertEqual(self.try_(" anna ", PW["Anna"]), 200)
        self.assertEqual(self.try_("Anna", "annas lo\u0308senord"), 200)   # ö som två tecken (Mac)
        wrong = [client().post("/api/login", json={"name": n, "password": p}) for n, p in
                 (("Anna", PW["Bo"]), ("Finns inte", PW["Bo"]), ("Anna", ""), ("Anna", "x" * 5000))]
        self.assertEqual({(r.status_code, r.text) for r in wrong}, {(401, wrong[0].text)})

    def test_kakans_egenskaper(self):
        for base, secure in (("http://127.0.0.1:8090", False), ("https://127.0.0.1", True)):
            r = client(base=base).post("/api/login", json={"name": "Bo", "password": PW["Bo"]})
            cookie = r.headers["set-cookie"].lower()
            self.assertIn("httponly", cookie)
            self.assertIn("samesite=strict", cookie)
            self.assertEqual("secure" in cookie, secure)
        self.assertIn("no-cache", self.anna.get(f"/api/jobs/{self.old}/image").headers["cache-control"])

    def test_utloggning_galler_pa_servern(self):
        token = self.anna.cookies["tyda_login"]
        self.assertEqual(self.anna.post("/api/logout").status_code, 200)
        self.assertEqual(self.c.get("/api/jobs", headers={"cookie": f"tyda_login={token}"}).status_code, 401)
        self.assertEqual(self.bo.get("/api/jobs").status_code, 200)

    def test_inloggningen_overlever_omstart_men_gar_ut(self):
        server.accounts = acc.Accounts(server.accounts.file.parent)
        self.assertEqual(self.anna.get("/api/jobs").status_code, 200)
        later = acc.time.time() + acc.LOGIN_DAYS * 86400 + 1
        with mock.patch.object(acc.time, "time", return_value=later):
            self.assertEqual(self.anna.get("/api/jobs").status_code, 401)

    def test_byte_av_losenord(self):
        other = client("Anna")
        change = lambda old, new: self.anna.post("/api/password", json={"old": old, "new": new}).status_code
        self.assertEqual(change("fel lösenord", "nytt lösenord"), 403)
        self.assertEqual(change(PW["Anna"], "kort"), 422)
        self.assertEqual(change(PW["Anna"], "nytt lösenord"), 200)
        self.assertEqual([c.get("/api/jobs").status_code for c in (self.anna, other, self.bo)], [200, 401, 200])
        self.assertEqual((self.try_("Anna", PW["Anna"]), self.try_("Anna", "nytt lösenord")), (401, 200))

    def test_gissningar_bromsas(self):
        codes = [self.try_("Anna", f"gissning nummer {i}") for i in range(acc.MAX_FAILS + 1)]
        self.assertEqual(codes, [401] * acc.MAX_FAILS + [429])
        self.assertEqual(self.try_("Anna", PW["Anna"]), 429)
        self.assertEqual(self.anna.get("/api/jobs").status_code, 200)   # den som är inloggad märker inget
        self.assertEqual(self.try_("Bo", PW["Bo"]), 200)
        with mock.patch.object(acc.time, "monotonic", return_value=acc.time.monotonic() + acc.FAIL_WINDOW_S + 1):
            self.assertEqual(self.try_("Anna", PW["Anna"]), 200)

    def test_manga_samtidiga_forsok_tar_inte_alla_tradar(self):
        release, codes = threading.Event(), []
        with mock.patch.object(acc, "_matches", lambda *a: release.wait(5) and False):
            ts = [threading.Thread(target=lambda: codes.append(self.try_("Bo", "gissning"))) for _ in range(12)]
            [t.start() for t in ts]
            for _ in range(100):
                if len(codes) == 8:
                    break
                acc.time.sleep(0.05)
            self.assertEqual(codes, [429] * 8)
            release.set()
            [t.join() for t in ts]


class Terminal(WithAccounts):
    def run_(self, *argv, pw=()):
        out = io.StringIO()
        with redirect_stdout(out), mock.patch.object(acc.getpass, "getpass", side_effect=list(pw)):
            acc.main(list(argv), server.accounts)
        return out.getvalue()

    def test_kommandon(self):
        self.assertIn("Anna  (huvudkonto)", self.run_("list"))
        self.run_("add", "Cia", pw=[PW["Cia"], PW["Cia"]])
        cia = client("Cia")
        self.run_("rename", "Cia", "Cecilia")
        self.assertEqual(cia.get("/api/me").json()["name"], "Cecilia")
        made = re.search(r"Lösenord: (\S+)", self.run_("password", "cecilia", pw=[""])).group(1)
        self.assertEqual(cia.get("/api/me").status_code, 401)
        self.assertEqual(client().post("/api/login", json={"name": "Cecilia", "password": made}).status_code, 200)
        self.run_("remove", "Cecilia")
        for argv, pw in ((("remove", "Anna"), ()), (("remove", "Cecilia"), ()), (("add", "ANNA"), ["långt nog nu"] * 2),
                         (("add", "Dan"), ["kort", "kort"]), (("add", "Dan"), ["långt nog nu", "långt nog då"])):
            with self.subTest(argv=argv), self.assertRaises(SystemExit) as e:
                self.run_(*argv, pw=pw)
            self.assertIn("Fel:", str(e.exception))
        self.assertEqual([a.name for a in server.accounts.all()], ["Anna", "Bo"])


class WithoutAccounts(Base):
    def test_fungerar_som_forut_utan_konton(self):
        job = self.upload()
        self.assertFalse((server.SESSIONS / job / "owner.txt").exists())
        self.assertEqual(self.c.get("/api/me").json(), {"login": False, "name": None})
        self.assertEqual(self.c.post("/api/login", json={"name": "a", "password": "b"}).status_code, 409)

    def test_startar_inte_oppen_mot_natet_utan_konton(self):
        def start(*argv, **env):
            with mock.patch("sys.argv", ["server", *argv]), mock.patch.dict(os.environ, env), \
                    mock.patch.object(server, "ALLOWED_HOSTS", []), mock.patch("uvicorn.run") as run:
                server.main()
                return run.called
        self.assertTrue(start())
        for argv, env in ((["--host", "192.168.0.2"], {}), ([], {"HTR_ALLOWED_HOSTS": "tyda.example.se"})):
            with self.subTest(argv=argv, env=env), self.assertRaises(SystemExit):
                start(*argv, **env)
        self.assertTrue(start("--host", "192.168.0.2", HTR_LOGIN="off"))
        with mock.patch.object(acc, "SCRYPT", FAST):
            server.accounts.add("Anna", PW["Anna"])
        self.assertTrue(start("--host", "192.168.0.2"))


if __name__ == "__main__":
    unittest.main()
