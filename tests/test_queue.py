"""Kön mellan webbdelen och läsaren, inbyggd och fristående."""
import json
import socket
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

import uvicorn

import fake
import htr.reader as reader
import htr.server as server
import htr.tasks as tasks
from htr import ROOT
from htr.data import reviewed_lines
from htr.tasks import Task, TaskError, TaskQueue
from test_server import BOX, Base, jpeg

TOKEN = "t" * 40


def until(fn, seconds=10):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        v = fn()
        if v:
            return v
        time.sleep(0.02)
    raise AssertionError("hände inte i tid")


class Queue(unittest.TestCase):
    def test_lan_gar_ut_och_gammalt_svar_avvisas(self):
        q, t = TaskQueue(), Task("page", {})
        q.add(t)
        first = q.claim(["page"]).token
        self.assertIsNone(q.claim(["page"]))
        t.lease_until = 0
        second = q.claim(["page"]).token
        for call in (lambda: q.finish(t.id, first, {}), lambda: q.beat(t.id, first), lambda: q.finish(t.id, "", {})):
            with self.assertRaises(TaskError) as e:
                call()
            self.assertEqual(e.exception.code, 409)
        q.finish(t.id, second, {"a": 1})
        self.assertEqual((t.state, t.result, q.tasks), ("done", {"a": 1}, {}))

    def test_livstecken_forlanger_lanet(self):
        q, t = TaskQueue(), Task("page", {})
        q.add(t)
        token = q.claim(["page"]).token
        t.lease_until = time.monotonic() + 0.05
        q.beat(t.id, token)
        time.sleep(0.1)
        self.assertIsNone(q.claim(["page"]))

    def test_sida_som_kraschar_lasaren_blockerar_inte_kon(self):
        q, bad, good = TaskQueue(), Task("page", {}), Task("page", {})
        q.add(bad), q.add(good)
        for _ in range(tasks.MAX_ATTEMPTS):
            self.assertIs(q.claim(["page"]), bad)
            bad.lease_until = 0
        self.assertIs(q.claim(["page"]), good)
        self.assertEqual((bad.state, bad.error.message), ("failed", tasks.GAVE_UP))
        self.assertTrue(bad.done.is_set())

    def test_rad_gar_fore_sida(self):
        q = TaskQueue()
        page, ln = q.add(Task("page", {})), q.add(Task("line", {}))
        self.assertIs(q.claim(["line", "page"]), ln)
        self.assertIs(q.claim(["line", "page"]), page)


class Waiting(Base):
    """Fristående läsare som inte är igång: sidorna väntar."""

    def setUp(self):
        super().setUp()
        server.EXTERNAL, server.READER_TOKEN = True, TOKEN

    def put(self, name="sida.jpg", **data):
        r = self.c.post("/api/transcribe", files={"file": (name, jpeg(), "image/jpeg")}, data=data)
        self.assertEqual(r.status_code, 202, r.text)
        return r.json()["job_id"]

    def state(self, job):
        return self.c.get(f"/api/jobs/{job}/state").json()

    def read(self):
        """En fristående läsare som tar en uppgift."""
        t = server.queue.claim(["page"])
        try:
            server.queue.finish(t.id, t.token, reader.execute(t.kind, t.params, [t.image(0)]))
        except TaskError as e:
            server.queue.fail(t.id, t.token, e.code, e.message)
        return t.id

    def test_sidan_vantar_och_syns_inte_som_granskning(self):
        job = self.put(folder="Nystad", context="dödbok")
        self.assertEqual({k: self.state(job)[k] for k in ("state", "reader_online")}, {"state": "waiting", "reader_online": False})
        listed = self.c.get("/api/jobs").json()
        self.assertEqual([(j["job_id"], j["state"], j["folder"], j["context"]) for j in listed], [(job, "waiting", "Nystad", "dödbok")])
        self.assertEqual(self.c.get(f"/api/jobs/{job}/thumb").status_code, 200)
        self.assertEqual(self.c.delete("/api/folders/Nystad").status_code, 409)
        for r in (self.c.get(f"/api/jobs/{job}"), self.c.get(f"/api/jobs/{job}/export"),
                  self.c.put(f"/api/jobs/{job}/review", json={"lines": {}})):
            self.assertEqual(r.status_code, 409)
        self.assertEqual(reviewed_lines(server.SESSIONS), [])
        self.read()
        self.assertEqual(self.state(job)["state"], "done")
        j = self.c.get(f"/api/jobs/{job}").json()
        self.assertEqual((j["n_lines"], j["folder"], j["doc_context"], j["filename"]), (3, "Nystad", "dödbok", "sida.jpg"))
        self.assertEqual(sorted(p.name for p in (server.SESSIONS / job).iterdir()),
                         ["context.txt", "folder.txt", "image.jpg", "result.json", "thumb.jpg"])
        self.assertEqual(list(server.WAITING.iterdir()), [])

    def test_omstart_behaller_turordningen(self):
        a, b, c = self.put(), self.put(), self.put()
        server.queue.claim(["page"])   # a läses när tjänsten startas om
        fake.restart()
        self.assertEqual([self.state(x)["ahead"] for x in (a, b, c)] if self.c.get("/api/health") else None, [0, 1, 2])
        self.assertEqual([self.read() for _ in range(3)], [a, b, c])

    def test_avbrott_mellan_resultat_och_flytt(self):
        job = self.put()
        with mock.patch.object(server, "_move_to_sessions", side_effect=OSError("avbrott")), self.assertRaises(OSError):
            self.read()
        fake.restart()
        self.c.get("/api/health")
        self.assertEqual(self.c.get(f"/api/jobs/{job}").json()["n_lines"], 3)

    def test_misslyckad_sida_kan_lasas_igen(self):
        job = self.put()
        with mock.patch.object(reader.holder, "run", side_effect=TaskError(503, "Grafikminnet räcker inte")):
            self.read()
        self.assertEqual((self.state(job)["state"], self.state(job)["error"]), ("failed", "Grafikminnet räcker inte"))
        fake.restart()
        self.c.get("/api/health")
        self.assertEqual((self.state(job)["state"], self.state(job)["error"]), ("failed", "Grafikminnet räcker inte"))
        self.assertIsNone(server.queue.claim(["page"]))
        self.assertEqual(self.c.post(f"/api/jobs/{job}/retry").json()["state"], "waiting")
        self.assertEqual(self.c.post(f"/api/jobs/{job}/retry").status_code, 409)
        self.read()
        self.assertEqual(self.state(job)["state"], "done")

    def test_borttagen_under_lasningen(self):
        job = self.put()
        t = server.queue.claim(["page"])
        self.assertEqual(self.c.delete(f"/api/jobs/{job}").status_code, 200)
        with self.assertRaises(TaskError):
            server.queue.finish(t.id, t.token, reader.execute(t.kind, t.params, [jpeg()]))
        self.assertEqual(self.c.get("/api/jobs").json(), [])
        self.assertEqual(self.c.get(f"/api/jobs/{job}/state").status_code, 404)
        self.assertTrue((server.SESSIONS.parent / "sessions_deleted" / job / "upload").exists())

    def test_trasigt_resultat_blir_ingen_granskning(self):
        job = self.put()
        t = server.queue.claim(["page"])
        with self.assertRaises(TaskError):
            server.queue.finish(t.id, t.token, {"regions": []})
        self.assertEqual(self.state(job)["state"], "failed")
        self.assertFalse((server.SESSIONS / job).exists())

    def test_rad_utan_lasare_ger_fel_direkt(self):
        job = self.put()
        self.read()
        server.queue.readers.clear()
        r = self.c.put(f"/api/jobs/{job}/lines/r1l1/polygon", json={"polygon": BOX})
        self.assertEqual((r.status_code, r.json()["detail"]), (503, tasks.OFFLINE))
        self.assertEqual(server.queue.tasks, {})

    def test_nyckel_kravs(self):
        body = {"name": "x", "kinds": ["page"]}
        with mock.patch.object(server, "CLAIM_WAIT_S", 0):
            for head, code in (({}, 401), ({"Authorization": "Bearer fel"}, 401), ({"Authorization": f"Bearer {TOKEN}"}, 200)):
                self.assertEqual(self.c.post("/api/reader/claim", json=body, headers=head).status_code, code)
            server.EXTERNAL = False   # inbyggd läsare: ändpunkterna finns inte utåt
            self.assertEqual(self.c.post("/api/reader/claim", json=body, headers={"Authorization": f"Bearer {TOKEN}"}).status_code, 404)


class OverHttp(Base):
    """Fristående läsare mot en riktig webbserver på 127.0.0.1."""

    def setUp(self):
        super().setUp()
        server.EXTERNAL, server.READER_TOKEN = True, TOKEN
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.web = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="error"))
        t = threading.Thread(target=self.web.run, daemon=True)
        t.start()
        until(lambda: self.web.started)
        p = mock.patch.object(server, "CLAIM_WAIT_S", 0.5)
        p.start()
        self.reader = reader.Reader(reader.HttpClient(f"http://127.0.0.1:{port}", TOKEN, "prov"))

        def stop():
            self.reader.stopping.set()
            for th in self.reader.threads:
                if th.is_alive():
                    th.join(5)
            self.web.should_exit = True
            t.join(10)
            p.stop()
        self.addCleanup(stop)

    def test_sida_rad_och_ai_fraga(self):
        job = self.c.post("/api/transcribe", files={"file": ("a.jpg", jpeg((200, 100), 6))}, data={"wait": "false"}).json()["job_id"]
        self.assertEqual(self.c.get(f"/api/jobs/{job}/state").json()["state"], "waiting")
        self.reader.start()
        until(lambda: self.c.get(f"/api/jobs/{job}/state").json()["state"] == "done")
        self.assertEqual(self.pipe.sizes, [(100, 200)])   # läsaren vrider mobilfotot på samma sätt
        self.assertEqual(self.redraw(job, "r1l1")["diplomatic"], "Anno 1748")
        with mock.patch.object(reader.assist, "ask", autospec=True, return_value={"answer": "å"}) as ask:
            r = self.c.post(f"/api/jobs/{job}/ask", json={"line_id": "r1l2", "question": "vad står det?"})
        self.assertEqual(r.json(), {"answer": "å"})
        self.assertEqual(ask.call_args.kwargs["reading"], "den gamla texten")
        with mock.patch.object(reader.assist, "ask", autospec=True, side_effect=reader.assist.AssistError("svarar inte")):
            r = self.c.post(f"/api/jobs/{job}/ask", json={"line_id": "r1l2", "question": "?"})
        self.assertEqual((r.status_code, r.json()["detail"]), (503, "svarar inte"))
        h = self.c.get("/api/health").json()
        self.assertEqual(h["reader"], {"type": "external", "online": True})

    def test_jamforelse_och_modern(self):
        self.reader.start()
        until(lambda: server.queue.online("compare"))
        job = self.upload()
        with mock.patch.object(reader.assist, "compare", autospec=True, return_value={"votes": {}}) as cmp:
            r = self.c.post(f"/api/jobs/{job}/compare", json={"line_id": "r1l1", "candidates": ["Anno gamla", "Anno 1"], "same_hand": True})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual([e["label"] for e in cmp.call_args.kwargs["examples"]], r.json()["same_hand"]["examples"])
        self.assertEqual(len(r.json()["same_hand"]["examples"]), 1)
        with mock.patch.object(reader.assist, "modernize_block", autospec=True, side_effect=lambda title, kind, lines, document: {"text": title}):
            r = self.c.post(f"/api/jobs/{job}/ai_modern", json={"blocks": [{"title": t, "kind": "text", "lines": ["x"]} for t in "ab"]})
        self.assertEqual([b["text"] for b in r.json()["blocks"]], ["a", "b"])
        self.assertEqual(r.json()["model"], reader.assist.LLM_MODEL)


class Separation(unittest.TestCase):
    def test_webbdelen_laddar_inte_torch(self):
        code = "import sys, htr.server; print([m for m in ('torch', 'transformers', 'ultralytics') if m in sys.modules])"
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT / "src", capture_output=True, text=True)
        self.assertEqual(out.stdout.strip(), "[]", out.stderr)

    def test_nyckeln_skickas_inte_okrypterat(self):
        for url in ("http://tyda.example.se", "http://127.0.0.1.example.se", "ftp://127.0.0.1"):
            with self.assertRaises(SystemExit):
                reader.HttpClient(url, TOKEN, "x")
        for url in ("https://tyda.example.se", "http://127.0.0.1:8090"):
            reader.HttpClient(url, TOKEN, "x")


if __name__ == "__main__":
    unittest.main()
