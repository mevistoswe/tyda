"""Låtsasmodell och tillfällig datamapp, så att servern kan testas utan GPU, modeller eller egna granskningar."""
import tempfile
from pathlib import Path

import htr.reader as reader
import htr.server as server
from htr import modes
from htr.accounts import Accounts
from htr.limits import Limits
from htr.tasks import TaskQueue


def line(i, text):
    y = 30 * i
    return {"id": f"r1l{i + 1}", "polygon": [[0, y], [90, y], [90, y + 20], [0, y + 20]], "bbox": [0, y, 90, y + 20],
            "diplomatic": text, "confidence": 0.9, "words": [{"t": w, "c": 0.9} for w in text.split()]}


class FakePipe:
    def __init__(self):
        self.sizes, self.reread = [], "Anno 1748"

    def transcribe(self, img, settings, two_page, layout, models):
        self.models = [m.name for m in models]
        self.sizes.append(img.size)
        lines = [line(0, "Anno 174"), line(1, "den gamla texten"), line(2, "Summa")]
        return {"width": img.width, "height": img.height, "layout": {"0": "text"}, "n_lines": 3,
                "regions": [{"id": "r1", "kind": "main", "page": 0, "polygon": [[0, 0], [90, 0], [90, 90], [0, 90]],
                             "bbox": [0, 0, 90, 90], "lines": lines}],
                "rows": [{"id": f"row{k + 1}", "page": 0, "layout": "text", "region": "r1", "lines": [ln["id"]]}
                         for k, ln in enumerate(lines)],
                "models": {"recognizer": "fake"}, "timing_s": {"segmentation": 0, "recognition": 0}}

    def recognize_crops(self, crops, settings, models):
        self.models = [m.name for m in models]
        return [{"text": self.reread, "confidence": 0.8, "words": []} for _ in crops], [[] for _ in crops], ["fake"]


def install() -> FakePipe:
    tmp = Path(tempfile.mkdtemp(prefix="tyda-test-"))
    server.SESSIONS = tmp / "data" / "sessions"
    server.FOLDERS = tmp / "data" / "folders.json"
    server.WAITING = tmp / "data" / "waiting"
    server.accounts = Accounts(tmp / "data")
    server.limits = Limits(tmp / "data" / "usage.json")
    server.EXTERNAL, server.READER_TOKEN = False, ""
    pipe = FakePipe()
    reader.holder.run = lambda fn: fn(pipe)
    modes.missing = lambda mode: []   # modellerna behöver inte vara hämtade
    restart()
    return pipe


def restart():
    """Som när tjänsten startas om: tom kö i minnet, bara filerna finns kvar."""
    server.queue.closed = True
    server.queue, server._started = TaskQueue(), False
