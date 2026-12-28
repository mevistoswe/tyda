"""Kör:  source env.sh && python -m unittest discover -s tests"""
import io
import json
import shutil
import threading
import unicodedata
import unittest
import xml.etree.ElementTree as ET
from unittest import mock
from urllib.parse import quote

from fastapi.testclient import TestClient
from PIL import Image

import fake
import htr.reader as reader
import htr.server as server
from htr import modes
from htr.data import reviewed_lines
from htr.tasks import TaskError

BOX = [[0, 0], [99, 0], [99, 20], [0, 20]]


def jpeg(size=(200, 100), orientation=None):
    b, kw = io.BytesIO(), {}
    if orientation:
        kw["exif"] = Image.Exif()
        kw["exif"][0x0112] = orientation
    Image.new("RGB", size, "white").save(b, "JPEG", **kw)
    return b.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        self.pipe = fake.install()
        self.addCleanup(shutil.rmtree, server.SESSIONS.parents[1], True)
        self.c = TestClient(server.app, base_url="http://127.0.0.1:8090")

    def upload(self, data=None):
        r = self.c.post("/api/transcribe", files={"file": ("sida.jpg", data or jpeg(), "image/jpeg")})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()["job_id"]

    def review(self, job, lines=None, status=None):
        r = self.c.put(f"/api/jobs/{job}/review", json={"lines": lines or {}, "status": status or {}})
        self.assertEqual(r.status_code, 200, r.text)

    def redraw(self, job, line):
        r = self.c.put(f"/api/jobs/{job}/lines/{line}/polygon", json={"polygon": BOX})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def training(self):
        return [(x["idx"], x["text"], x["sure_words"]) for x in reviewed_lines(server.SESSIONS)]


class Redraw(Base):
    def test_godkannande_foljer_inte_med_till_ny_lasning(self):
        job = self.upload()
        self.review(job, status={"r1l1": {"status": "sure", "special_script": True},
                                 "r1l2": {"status": "partial", "sure": [0, 2]}, "r1l3": {"status": "sure"}})
        self.assertTrue(self.redraw(job, "r1l1")["approval_reset"])
        self.assertTrue(self.redraw(job, "r1l2")["approval_reset"])
        self.assertEqual(self.training(), [("r1l3", "Summa", None)])
        ln = self.c.get(f"/api/jobs/{job}").json()["regions"][0]["lines"][0]
        self.assertEqual((ln["status"], ln["special_script"], ln["diplomatic"]), ("none", True, "Anno 1748"))
        self.assertEqual(ln["history"][0]["diplomatic"], "Anno 174")

    def test_egen_text_behaller_status(self):
        job = self.upload()
        self.review(job, {"r1l1": "Anno 1749"}, {"r1l1": {"status": "sure"}})
        self.assertFalse(self.redraw(job, "r1l1")["approval_reset"])
        self.assertEqual(self.training(), [("r1l1", "Anno 1749", None)])

    def test_gammal_flik_godkanner_inte_ny_lasning(self):
        job = self.upload()
        self.redraw(job, "r1l1")
        self.review(job, status={"r1l1": {"status": "sure", "text": "Anno 174"}})
        self.assertEqual(self.training(), [("r1l1", "Anno 174", None)])

    def test_aldre_sidmarkering(self):
        job = self.upload()
        (server.SESSIONS / job / "review_state.json").write_text('{"verified": true}')
        self.redraw(job, "r1l1")
        self.assertEqual([x[0] for x in self.training()], ["r1l2", "r1l3"])

    def test_sparat_under_omlasning_bevaras(self):
        job = self.upload()

        def slow(fn):
            self.review(job, {"r1l2": "den gambla texten"}, {"r1l2": {"status": "sure"}})
            return fn(self.pipe)
        with mock.patch.object(reader.holder, "run", slow):
            self.redraw(job, "r1l1")
        self.assertEqual(self.training(), [("r1l2", "den gambla texten", None)])


class TwoTabs(Base):
    def put(self, job, version, lines=None, status=None):
        return self.c.put(f"/api/jobs/{job}/review", json={"lines": lines or {}, "status": status or {}, "version": version})

    def version(self, job):
        return self.c.get(f"/api/jobs/{job}").json()["version"]

    def test_andra_fliken_skriver_inte_over(self):
        job = self.upload()
        v = self.version(job)
        first = self.put(job, v, {"r1l1": "Anno 1748"}, {"r1l1": {"status": "sure"}})
        self.assertEqual(first.status_code, 200)
        self.assertEqual(self.put(job, v, {"r1l2": "annat"}).status_code, 409)
        self.assertEqual(self.training(), [("r1l1", "Anno 1748", None)])
        # samma innehåll igen är ingen konflikt, och den första fliken kan fortsätta spara
        self.assertEqual(self.put(job, v, {"r1l1": "Anno 1748"}, {"r1l1": {"status": "sure"}}).status_code, 200)
        self.assertEqual(first.json()["version"], self.version(job))
        self.assertEqual(self.put(job, first.json()["version"], {"r1l1": "Anno 1749"}).status_code, 200)

    def test_omritning_i_annan_flik(self):
        job = self.upload()
        v = self.version(job)
        j = self.redraw(job, "r1l1")
        self.assertEqual((j["version_before"], j["version"]), (v, self.version(job)))
        self.assertEqual(self.put(job, v, {"r1l2": "annat"}).status_code, 409)
        self.assertEqual(self.put(job, j["version"], {"r1l2": "annat"}).status_code, 200)

    def test_version_finns_inte_i_export(self):
        self.assertNotIn("version", self.c.get(f"/api/jobs/{self.upload()}/export?format=json").json())


class Files(Base):
    def test_avbruten_skrivning_lamnar_gamla_filen(self):
        job = self.upload()
        self.review(job, {"r1l1": "Anno 1748"})
        d = server.SESSIONS / job
        before = (d / "reviewed.json").read_text()
        with mock.patch("htr.server.os.replace", side_effect=OSError("disken full")), self.assertRaises(OSError):
            self.review(job, {"r1l1": "annat"})
        self.assertEqual((d / "reviewed.json").read_text(), before)
        self.assertEqual([p.name for p in d.iterdir() if p.name.startswith(".")], [])

    def test_avbrott_ger_aldrig_ny_text_gammalt_godkannande(self):
        real = server._write_text
        for fail_at in range(1, 5):   # avbrott vid första, andra … skrivningen
            with self.subTest(fail_at=fail_at):
                job = self.upload()
                self.review(job, {"r1l1": "Anno 1748"}, {"r1l1": {"status": "sure"}, "r1l3": {"status": "sure"}})
                calls = []

                def write(path, text):
                    calls.append(path.name)
                    if len(calls) == fail_at:
                        raise OSError("disken full")
                    real(path, text)
                with mock.patch.object(server, "_write_text", write):
                    try:
                        self.review(job, {"r1l1": "Ej godkänd"}, {"r1l3": {"status": "sure"}})
                    except OSError:
                        pass
                mine = [(x["idx"], x["text"]) for x in reviewed_lines(server.SESSIONS) if x["page"] == job]
                self.assertNotIn(("r1l1", "Ej godkänd"), mine)
                self.assertIn(("r1l3", "Summa"), mine)   # orörda rader behåller sitt godkännande

    def test_aldre_sidmarkering_kan_aterkallas(self):
        job = self.upload()
        (server.SESSIONS / job / "review_state.json").write_text('{"verified": true}')
        self.assertEqual(len(self.training()), 3)
        self.review(job, status={"r1l2": {"status": "sure"}})
        self.assertEqual([x[0] for x in self.training()], ["r1l2"])
        self.review(job)
        self.assertEqual(self.training(), [])
        self.assertEqual(self.c.get("/api/jobs").json()[0]["sure"], 0)

    def test_ny_installation(self):
        self.assertFalse(server.SESSIONS.exists())
        self.assertEqual(self.c.get("/api/jobs").json(), [])
        self.assertEqual(self.c.get("/api/folders").json(), [])
        self.assertEqual(self.c.post("/api/folders", json={"folder": "Nystad"}).json(), ["Nystad"])


class Service(Base):
    def test_export_med_alla_filnamn(self):
        job = self.upload()
        f = server.SESSIONS / job / "result.json"
        for name in ("Kyrkoräkning.jpg", unicodedata.normalize("NFD", "Kyrkoräkning.jpg"), "dödbok – 1861.jpg",
                     'a"b & <c>.jpg', "rad\r\nX-Ond: 1.jpg"):
            f.write_text(json.dumps({**json.loads(f.read_text()), "filename": name}))
            stem = unicodedata.normalize("NFC", name.removesuffix(".jpg"))
            for fmt in ("txt", "json", "pagexml"):
                with self.subTest(name=name, fmt=fmt):
                    r = self.c.get(f"/api/jobs/{job}/export?format={fmt}")
                    self.assertEqual(r.status_code, 200)
                    self.assertIn(quote(stem, safe=""), r.headers["content-disposition"])
                    self.assertNotIn("x-ond", r.headers)
                    if fmt == "pagexml":
                        ET.fromstring(r.content)

    def test_mobilfoto_vrids(self):
        job = self.upload(jpeg((200, 100), orientation=6))
        self.assertEqual(self.pipe.sizes, [(100, 200)])
        with Image.open(server.SESSIONS / job / "image.jpg") as img:
            self.assertEqual((img.size, img.getexif().get(0x0112, 1)), ((100, 200), 1))

    def test_andra_anrop_vantar_inte_pa_transkribering(self):
        started, release = threading.Event(), threading.Event()

        def slow(fn):
            started.set()
            release.wait(10)
            return fn(self.pipe)
        with mock.patch.object(reader.holder, "run", slow), self.c:   # with: en gemensam händelseloop
            t = threading.Thread(target=self.upload)
            t.start()
            self.assertTrue(started.wait(5))
            done = threading.Event()
            q = threading.Thread(target=lambda: (self.c.get("/api/folders"), done.set()))
            q.start()
            answered = done.wait(3)
            release.set()
            t.join(); q.join()
        self.assertTrue(answered, "anropet fick vänta på transkriberingen")

    def test_modellval(self):
        ids = [m["id"] for m in self.c.get("/api/health").json()["modes"]]
        self.assertEqual(ids, ["fast", "lion", "swe2", "max", "all"])
        mc, lion, swe2 = modes.MODEL_DIR.name, modes.LION.name, modes.SWE2.name
        for mode, models in (("fast", [mc]), ("lion", [lion]), ("max", [mc, lion]), ("all", [mc, lion, swe2])):
            with self.subTest(mode=mode):
                r = self.c.post("/api/transcribe", files={"file": ("a.jpg", jpeg())}, data={"mode": mode}).json()
                self.assertEqual(self.pipe.models, models)
                self.pipe.models = None   # omläsning av en rad använder samma modeller som jobbet
                self.c.put(f"/api/jobs/{r['job_id']}/lines/r1l1/polygon", json={"polygon": BOX})
                self.assertEqual(self.pipe.models, models)

    def test_modell_som_saknas(self):
        with mock.patch.object(modes, "missing", lambda mode: ["x"] if mode == "lion" else []):
            self.assertNotIn("lion", [m["id"] for m in self.c.get("/api/health").json()["modes"]])
            for mode in ("lion", "finns-inte"):
                r = self.c.post("/api/transcribe", files={"file": ("a.jpg", jpeg())}, data={"mode": mode})
                self.assertEqual(r.status_code, 422)
        self.assertEqual(list(server.SESSIONS.glob("*")), [])

    def test_minnesbrist(self):
        for fails, code in ((1, None), (2, 503)):
            with self.subTest(fails=fails), mock.patch.object(reader, "HTRPipeline") as pipeline, \
                    mock.patch.object(reader.assist, "unload") as unload, mock.patch.object(reader.time, "sleep"):
                pipeline.side_effect = lambda *a, **k: object()
                holder, seen = reader.ModelHolder(), []

                def fn(pipe):
                    seen.append(pipe)
                    if len(seen) <= fails:
                        raise reader.torch.OutOfMemoryError("fullt")
                    return "klart"
                if code:
                    with self.assertRaises(TaskError) as e:
                        holder.run(fn)
                    self.assertEqual(e.exception.code, code)
                    self.assertIsNone(holder.pipe)   # minnet lämnas tillbaka
                else:
                    self.assertEqual(holder.run(fn), "klart")
                self.assertIsNot(seen[0], seen[1])   # omförsöket börjar med tomt minne
                unload.assert_called_once()

    def test_okant_vardnamn_avvisas(self):
        for host, code in (("127.0.0.1:8090", 200), ("localhost:8090", 200), ("ond.example", 400)):
            self.assertEqual(self.c.get("/api/jobs", headers={"host": host}).status_code, code, host)


if __name__ == "__main__":
    unittest.main()
