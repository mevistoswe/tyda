"""Import av PAGE XML och gränserna per konto."""
import io
import json
import threading
import unittest
import zipfile
from unittest import mock

from PIL import Image

import fake
import htr.limits as lim
import htr.server as server
from htr import assist, importer
from htr.data import reviewed_lines
from test_accounts import WithAccounts
from test_server import BOX, Base, jpeg

NS = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15"


def ln(i, text, y, extra="", coords=True, x=(10, 190)):
    c = f'<Coords points="{x[0]},{y} {x[1]},{y} {x[1]},{y + 15} {x[0]},{y + 15}"/>' if coords else ""
    t = f"<TextEquiv><Unicode>{text}</Unicode></TextEquiv>" if text is not None else ""
    return f'<TextLine id="l{i}" custom="readingOrder {{index:{i};}}">{c}{extra}{t}</TextLine>'


def page(body, image="sida.jpg", size=(200, 100), ns=NS, meta=""):
    return (f'<?xml version="1.0" encoding="UTF-8"?><PcGts xmlns="{ns}"><Metadata>{meta}</Metadata>'
            f'<Page imageFilename="{image}" imageWidth="{size[0]}" imageHeight="{size[1]}">{body}</Page></PcGts>').encode()


def region(*lines, id="a", tag="TextRegion", attr=""):
    return f'<{tag} id="{id}" {attr}><Coords points="0,0 199,0 199,99 0,99"/>{"".join(lines)}</{tag}>'


TWO = region(ln(1, "Summa ſ¬", 40), ln(0, "Anno 1748", 10))
TRANSKRIBUS = '<Creator>prov=READ-COOP</Creator><TranskribusMetadata status="GT" imgUrl="http://127.0.0.1:1/hemligt"/>'


def zipped(files: dict) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return b.getvalue()


def texts(job):
    return [x["diplomatic"] for r in job["regions"] for x in r["lines"]]


class Import(Base):
    def send(self, files, c=None, name="Dombok 1748.zip", **data):
        data_ = files if isinstance(files, bytes) else zipped(files)
        return (c or self.c).post("/api/import", files={"file": (name, data_)}, data=data)

    def one(self, xml, image=None):
        r = self.send({"sida.jpg": image or jpeg(), "sida.xml": xml})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["skipped"], [])
        return self.c.get(f"/api/jobs/{r.json()['imported'][0]}").json(), r.json()

    def refused(self, xml, image=None):
        r = self.send({"sida.jpg": image or jpeg(), "sida.xml": xml}).json()
        self.assertEqual((r["imported"], len(r["skipped"])), ([], 1), r)
        self.assertEqual(self.c.get("/api/jobs").json(), [])
        return r["skipped"][0]["reason"]

    def test_transkribus(self):
        r = self.send({"123/Dombok/mets.xml": "<mets/>", "123/Dombok/metadata.xml": "<trpDocMetadata/>",
                       "123/Dombok/0001.jpg": jpeg(), "123/Dombok/page/0001.xml": page(TWO, "0001.jpg", meta=TRANSKRIBUS),
                       "__MACOSX/123/._0001.xml": "skräp"}).json()
        self.assertEqual((len(r["imported"]), r["skipped"], r["folder"]), (1, [], "Dombok 1748"))
        listed = self.c.get("/api/jobs").json()[0]
        self.assertEqual((listed["filename"], listed["folder"], listed["imported"], listed["sure"], listed["n_lines"]),
                         ("0001.jpg", "Dombok 1748", "Transkribus", 0, 2))
        job = self.c.get(f"/api/jobs/{r['imported'][0]}").json()
        self.assertEqual(texts(job), ["Anno 1748", "Summa ſ¬"])   # läsordning ur filen, stavningen orörd
        self.assertEqual(job["imported"]["status"], "GT")
        self.assertEqual({x["confidence"] for x in job["regions"][0]["lines"]}, {None})
        self.assertTrue((server.SESSIONS / r["imported"][0] / "import.xml").exists())

    def test_escriptorium(self):
        ns = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"
        base = '<Baseline points="10,60 190,62"/>'
        body = region(ln(0, "Första", 10), ln(1, "Bara grundlinje", 0, base, coords=False))
        r = self.send({"METS.xml": "<mets/>", "a.jpg": jpeg(), "a.xml": page(body, "a.jpg", ns=ns, meta="<Creator>eScriptorium</Creator>")}).json()
        job = self.c.get(f"/api/jobs/{r['imported'][0]}").json()
        self.assertEqual((texts(job), job["imported"]["from"]), (["Första", "Bara grundlinje"], "eScriptorium"))
        x0, y0, x1, y1 = job["regions"][0]["lines"][1]["bbox"]
        self.assertTrue(y0 < 60 < y1 and 8 < y1 - y0 < 30, (y0, y1))

    def test_egen_export_gar_att_importera(self):
        job = self.upload()
        self.review(job, {"r1l1": "Anno 1749 & <b>"})
        xml = self.c.get(f"/api/jobs/{job}/export?format=pagexml").content
        size = self.c.get(f"/api/jobs/{job}").json()
        back, _ = self.one(xml.replace(b"imageFilename=\"sida.jpg\"", b"imageFilename=\"x.jpg\""))
        self.assertEqual((size["width"], back["width"]), (200, 200))
        self.assertEqual((texts(back), back["imported"]["from"]), (["Anno 1749 & <b>", "den gamla texten", "Summa"], "Tyda"))
        again = self.c.get(f"/api/jobs/{back['job_id']}/export?format=pagexml").text
        self.assertNotIn("conf=", again)
        self.assertIn("importerad från Tyda", self.c.get(f"/api/jobs/{back['job_id']}/export").text)

    def test_regionernas_ordning_och_marginal(self):
        order = ('<ReadingOrder><OrderedGroup id="g"><RegionRefIndexed index="1" regionRef="a"/>'
                 '<RegionRefIndexed index="0" regionRef="b"/></OrderedGroup></ReadingOrder>')
        job, _ = self.one(page(order + region(ln(0, "sist", 10)).replace("199,99 0,99", "199,30 0,30")
                               + region(ln(0, "först", 60), id="b", attr='type="marginalia"').replace("0,0 199,0", "0,50 199,50"), size=(200, 100)))
        self.assertEqual((texts(job), job["regions"][0]["kind"]), (["först", "sist"], "marginal"))

    def test_tabell(self):
        cells = "".join(f'<TableCell id="c{i}" row="{i // 2}" col="{i % 2}"><Coords points="0,0 9,0 9,9"/>'
                        + ln(0, t, 10 + 40 * (i // 2), x=(10, 80) if i % 2 == 0 else (110, 190)) + "</TableCell>"
                        for i, t in enumerate(["Per", "12", "Olof", "7"]))
        job, _ = self.one(page(region(cells, tag="TableRegion")))
        self.assertEqual([[t for x in row["lines"] for r in job["regions"] for y in r["lines"] if y["id"] == x
                           for t in [y["diplomatic"]]] for row in job["rows"]], [["Per", "12"], ["Olof", "7"]])

    def test_annan_storlek_och_vriden_bild(self):
        job, _ = self.one(page(TWO, size=(400, 200)))
        self.assertEqual(job["regions"][0]["lines"][0]["bbox"], [5, 5, 95, 12])
        turned = jpeg((200, 100), orientation=6)   # visas stående, men koordinaterna gäller den liggande
        job, _ = self.one(page(TWO), turned)
        self.assertEqual((job["width"], job["height"]), (200, 100))
        job, _ = self.one(page(TWO, size=(100, 200)), turned)
        self.assertEqual((job["width"], job["height"]), (100, 200))

    def test_det_som_gar_forlorat_raknas(self):
        body = region(ln(0, "med", 10), ln(1, "utan läge", 0, coords=False)) \
            + '<TextRegion id="z"><Coords points="0,0 9,0 9,9"/><TextEquiv><Unicode>hela</Unicode></TextEquiv></TextRegion>'
        job, r = self.one(page(body))
        self.assertEqual((texts(job), r["lost"]), (["med"], 2))

    def test_farlig_och_trasig_xml(self):
        bomb = '<!DOCTYPE x [<!ENTITY a "ha"><!ENTITY b "&a;&a;">]>'
        evil = page(TWO).decode().replace("<PcGts", bomb + "<PcGts").replace("Anno", "&b;")
        self.assertIn("DTD", self.refused(evil.encode()))
        self.assertIn("DTD", self.refused(evil.replace("UTF-8", "UTF-16").encode("utf-16")))
        self.assertIn("trasig", self.refused(page(TWO)[:-20]))
        self.assertIn("nivåer", self.refused(page("<TextRegion>" * 20000 + "</TextRegion>" * 20000)))
        self.assertIn("proportioner", self.refused(page(TWO, size=(100, 100))))
        self.assertIn("ingen text", self.refused(page(region(ln(0, None, 10)))))
        self.assertIn("ALTO", self.refused(b"<alto xmlns='http://www.loc.gov/standards/alto/ns-v4#'/>"))
        for points in ("x,y", "1", "nan,1 2,3 4,5", "1e999,1 2,2 3,3", "-5,-5 1e9,1e9 7,7"):
            xml = page(region(ln(0, "ok", 10), ln(1, "udda", 40).replace("10,40", points)))
            self.one(xml)

    def test_farlig_och_trasig_zip(self):
        self.assertEqual(self.send(b"inte en zip").status_code, 415)
        self.assertEqual(self.send({"a.txt": "x"}).status_code, 422)
        self.assertIn("bilden saknas", self.send({"s.xml": page(TWO)}).json()["skipped"][0]["reason"])
        self.assertIn("kunde inte läsa bilden", self.refused(page(TWO), b"inte en bild"))
        with mock.patch.object(importer, "MAX_XML", 1000):   # packas upp till mer än gränsen
            self.assertIn("för stor", self.refused(page(TWO + " " * 100000)))
        whole = zipped({"sida.jpg": jpeg(), "sida.xml": page(TWO)})
        i = whole.index(b"sida.xml") + 20
        r = self.send(whole[:i] + b"\xff" * 30 + whole[i + 30:]).json()
        self.assertIn("trasig", r["skipped"][0]["reason"])
        r = self.send({"../../ut.xml": page(TWO, "../../../ut.jpg"), "../../ut.jpg": jpeg()}).json()
        self.assertEqual(self.c.get(f"/api/jobs/{r['imported'][0]}").json()["filename"], "ut.jpg")
        self.assertEqual({p.name for p in server.SESSIONS.parent.iterdir()} - {"sessions", "waiting"}, set())

    def test_en_trasig_sida_stoppar_inte_resten(self):
        r = self.send({"a.jpg": jpeg(), "a.xml": page(TWO, "a.jpg"), "b.xml": b"<", "c.jpg": jpeg(), "c.xml": page(TWO, "c.jpg")}).json()
        self.assertEqual((len(r["imported"]), [s["file"] for s in r["skipped"]]), (2, ["b.xml"]))
        with mock.patch.object(importer, "MAX_PAGES", 1):
            r = self.send({"a.jpg": jpeg(), "a.xml": page(TWO, "a.jpg"), "c.jpg": jpeg(), "c.xml": page(TWO, "c.jpg")}).json()
        self.assertEqual((len(r["imported"]), len(r["skipped"])), (1, 1))

    def test_blir_inte_traningsdata(self):
        job, _ = self.one(page(TWO))
        self.review(job["job_id"], status={"r1l1": {"status": "sure"}})
        self.assertEqual(reviewed_lines(server.SESSIONS), [])
        self.assertEqual(self.c.get("/api/health").json()["training_data"]["sure_lines"], 0)

    def test_jamfor_med_tyda(self):
        job, _ = self.one(page(TWO))
        id_ = job["job_id"]
        self.review(id_, status={"r1l1": {"status": "sure"}})
        r = self.c.post(f"/api/jobs/{id_}/reread", json={})
        self.assertEqual((r.status_code, r.json()["lines"], r.json()["differ"]), (200, 2, 1), r.text)   # fake: "Anno 1748"
        after = self.c.get(f"/api/jobs/{id_}").json()
        self.assertEqual((texts(after), after["version"]), (texts(job), r.json()["version"]))
        self.assertEqual(after["regions"][0]["lines"][0]["status"], "sure")
        self.assertEqual([a["text"] for a in after["regions"][0]["lines"][1]["alternatives"]], ["Anno 1748"])
        self.assertEqual(self.c.post(f"/api/jobs/{self.upload()}/reread", json={}).status_code, 409)

    def test_omritad_rad_behaller_importerad_text_som_forslag(self):
        job, _ = self.one(page(TWO))
        self.redraw(job["job_id"], "r1l2")
        x = self.c.get(f"/api/jobs/{job['job_id']}").json()["regions"][0]["lines"][1]
        self.assertEqual((x["diplomatic"], x["confidence"]), ("Anno 1748", 0.8))
        self.assertIn({"model": "import", "text": "Summa ſ¬", "confidence": None}, x["alternatives"])

    def test_ai_fraga_om_importerad_rad(self):
        job, _ = self.one(page(TWO))
        with mock.patch("htr.reader.assist.ask", autospec=True, return_value={"answer": "ok"}) as ask:
            r = self.c.post(f"/api/jobs/{job['job_id']}/ask", json={"line_id": "r1l1", "question": "?"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(ask.call_args.kwargs["alternatives"], [{"text": "Anno 1748", "confidence": None}])

    def test_ai_hjalpen_klarar_rad_utan_sakerhet(self):
        answer = io.BytesIO(json.dumps({"message": {"content": '{"lasning": "Anno"}'}}).encode())
        with mock.patch("urllib.request.urlopen", return_value=answer) as sent:
            assist.ask(Image.new("RGB", (50, 20)), "?", "Anno", [{"text": "Anno", "confidence": None}, {"text": "Ano", "confidence": 0.5}], [], [], "")
        asked = sent.call_args.args[0].data.decode()
        self.assertIn("Anno (importerad); Ano (50 %)", asked)

    def test_avbruten_import_stadas_vid_start(self):
        d = server.WAITING / ("import-" + "a" * 32)
        d.mkdir(parents=True)
        self.assertEqual(self.c.get("/api/jobs").json(), [])
        self.assertFalse(d.exists())


class Sizes(Base):
    def test_for_stora_anrop_stoppas_medan_de_tas_emot(self):
        sent = []

        def body(n):
            for _ in range(n):
                sent.append(1)
                yield b"x" * 1024 * 1024
        for path, mb in (("/api/folders", 10), ("/api/login", 0)):
            sent.clear()
            r = self.c.post(path, content=body(mb + 5), headers={"content-type": "application/json"})
            self.assertEqual(r.status_code, 413, path)
        r = self.c.post("/api/transcribe", content=b"", headers={"content-length": str(10 ** 9)})
        self.assertEqual(r.status_code, 413)
        r = self.c.post("/api/reader/claim", content=b"x" * 20000, headers={"content-type": "application/json"})
        self.assertEqual(r.status_code, 413)   # utan rätt nyckel tas inget stort emot

    def test_full_disk(self):
        with mock.patch.object(lim.shutil, "disk_usage", return_value=mock.Mock(free=lim.GB)):
            r = self.c.post("/api/transcribe", files={"file": ("a.jpg", jpeg())})
            self.assertEqual((r.status_code, "full" in r.json()["detail"]), (507, True))
        self.assertEqual(self.c.get("/api/jobs").json(), [])


class PerAccount(WithAccounts):
    def test_import_ar_privat(self):
        z = zipped({"a.jpg": jpeg(), "a.xml": page(TWO, "a.jpg")})
        job = self.bo.post("/api/import", files={"file": ("b.zip", z)}).json()["imported"][0]
        self.assertEqual((self.ids(self.bo), self.ids(self.anna)), ({job}, {self.old}))
        self.assertEqual(self.anna.get("/api/folders").json(), ["Annas gamla"])

    def test_dagens_grans(self):
        server.limits.day = {"pages": 2, "ai": 1, "imports": 1}
        job = self.up(self.bo)
        self.up(self.bo)
        r = self.bo.post("/api/transcribe", files={"file": ("a.jpg", jpeg())})
        self.assertEqual((r.status_code, "2 sidor" in r.json()["detail"]), (429, True))
        poly = lambda: self.bo.put(f"/api/jobs/{job}/lines/r1l1/polygon", json={"polygon": BOX}).status_code
        self.assertEqual([poly(), poly()], [200, 429])
        z = zipped({f"{n}.{e}": d for n in "ab" for e, d in (("jpg", jpeg()), ("xml", page(TWO, f"{n}.jpg")))})
        r = self.bo.post("/api/import", files={"file": ("b.zip", z)}).json()
        self.assertEqual((len(r["imported"]), len(r["skipped"])), (1, 1))
        [self.up(self.anna) for _ in range(3)]   # huvudkontot har ingen gräns
        server.limits = lim.Limits(server.limits.file)   # omstart nollställer inte
        server.limits.day["pages"] = 2
        self.assertEqual(self.bo.post("/api/transcribe", files={"file": ("a.jpg", jpeg())}).status_code, 429)
        with mock.patch.object(lim.time, "strftime", return_value="2099-01-01"):
            server.limits.spend("x", "pages", 2)

    def test_utrymme_och_vantande(self):
        server.limits.storage = 10
        self.up(self.bo)
        self.assertEqual(self.bo.post("/api/transcribe", files={"file": ("a.jpg", jpeg())}).status_code, 507)
        self.up(self.anna)
        server.limits.storage, server.limits.waiting = lim.GB, 2
        fake.restart()
        with mock.patch.object(server, "EXTERNAL", True):
            codes = [self.bo.post("/api/transcribe", files={"file": ("a.jpg", jpeg())}).status_code for _ in range(3)]
        self.assertEqual(codes, [202, 202, 429])

    def test_ett_konto_kan_inte_ta_alla_tradar(self):
        release, codes, job = threading.Event(), [], self.up(self.bo)
        with mock.patch.object(server.queue, "run", side_effect=lambda *a: release.wait(5) and {"answer": ""}):
            ask = lambda: codes.append(self.bo.post(f"/api/jobs/{job}/ask", json={"line_id": "r1l1", "question": "?"}).status_code)
            ts = [threading.Thread(target=ask) for _ in range(6)]
            [t.start() for t in ts]
            for _ in range(100):
                if len(codes) == 3:
                    break
                threading.Event().wait(0.05)
            self.assertEqual(codes, [429] * 3)
            release.set()
            [t.join() for t in ts]
        self.assertEqual(server.limits.active, {})


if __name__ == "__main__":
    unittest.main()
