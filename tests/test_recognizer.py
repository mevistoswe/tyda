"""Avkodningen för teckenbaserade modeller och valet mellan flera läsningar. Inga modeller laddas."""
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from htr import pipeline
from htr.recognizer import ByteLineRecognizer, DecodeSettings


def byte_recognizer():
    r = object.__new__(ByteLineRecognizer)
    r.bos, r.letters = 259, {199: "Ä", 200: "Å", 217: "Ö", 231: "ä", 232: "å", 249: "ö"}
    r.model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=1))
    return r


def tokens(text):
    own = {"Ä": 199, "Å": 200, "Ö": 217, "ä": 231, "å": 232, "ö": 249}
    return [t for ch in text for t in ([own[ch]] if ch in own else [b + 3 for b in ch.encode()])]


class ByteTest(unittest.TestCase):
    def test_svenska_tecken_utan_falska_mellanslag(self):
        r = byte_recognizer()
        for text in ("på Åbo Öfre gården", "förⁿ 1/4 – daler", "½ tunna"):
            seq = torch.tensor([[259, *tokens(text), 1, 0, 0]])
            self.assertEqual(r._decode(seq), [text])

    def test_ordsakerhet_ar_osakraste_tecknet(self):
        r = byte_recognizer()
        toks = tokens("så här")
        logp = torch.zeros(len(toks)); logp[1] = torch.tensor(0.5).log()
        self.assertEqual(r._words(toks, logp, "så här"), [{"t": "så", "c": 0.5}, {"t": "här", "c": 1.0}])

    def test_trigramsparren_ar_av(self):
        self.assertEqual(ByteLineRecognizer._settings(DecodeSettings(no_repeat_ngram_size=3)).no_repeat_ngram_size, 0)


class ChoiceTest(unittest.TestCase):
    def read(self, names, cal):
        reads = {"a": ("från a", 0.9), "b": ("från b", 0.8), "c": ("från c", 0.7)}
        p = object.__new__(pipeline.HTRPipeline)
        p.default_dir, p._recognizers = "a", {
            pipeline._rel(n): SimpleNamespace(recognize_detailed=lambda crops, s, v=v: [
                {"text": v[0], "confidence": v[1], "words": []} for _ in crops]) for n, v in reads.items()}
        with mock.patch.object(pipeline, "_calibration", lambda: cal):
            return p.recognize_crops(["bild"], DecodeSettings(), names)

    def test_kalibreringen_avgor(self):
        curve = lambda rate: {"edges": [-20, 0], "rate": [rate]}   # noqa: E731
        det, alts, _ = self.read(["a", "b", "c"], {"a": curve(.3), "b": curve(.1), "c": curve(.2)})
        self.assertEqual(det[0]["text"], "från b")
        self.assertEqual([a["text"] for a in alts[0]], ["från a", "från b", "från c"])

    def test_utan_full_kalibrering_jamfors_sakerheten(self):
        det, _, _ = self.read(["a", "b"], {"b": {"edges": [-20, 0], "rate": [.1]}})
        self.assertEqual(det[0]["text"], "från a")

    def test_en_modell_ger_inga_alternativ(self):
        det, alts, used = self.read(["b"], {})
        self.assertEqual((det[0]["text"], alts), ("från b", [[]]))
        self.assertEqual(len(used), 1)


if __name__ == "__main__":
    unittest.main()
