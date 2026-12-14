"""CER och WER.

Huvudmåttet är *strikt*: ingen gemenisering, ingen borttagning av skiljetecken och
ingen normalisering av historisk stavning. "hwar" och "hvar" räknas alltså som fel,
eftersom målet är en diplomatisk (bokstavstrogen) transkribering.

Bara blanksteg normaliseras (flera mellanslag → ett, trimning), eftersom de inte
syns i handskriften.

CER/WER beräknas som *mikromedel*: summan av redigeringar delat med summan av
referenstecken (resp. ord) över alla rader. Långa rader väger alltså tyngre än
korta, vilket är samma konvention som jiwer och Riksarkivets modellkort använder.
"""
import re
import unicodedata

import jiwer


def clean(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    return re.sub(r"\s+", " ", s).strip()


def cer_wer(refs: list[str], hyps: list[str]) -> dict:
    refs = [clean(r) for r in refs]
    hyps = [clean(h) for h in hyps]
    keep = [i for i, r in enumerate(refs) if r]  # tomma referenser kan inte bedömas
    refs = [refs[i] for i in keep]
    hyps = [hyps[i] for i in keep]
    c = jiwer.process_characters(refs, hyps)
    w = jiwer.process_words(refs, hyps)
    n_chars = sum(len(r) for r in refs)
    n_words = sum(len(r.split()) for r in refs)
    return {
        "cer": c.cer, "wer": w.wer, "lines": len(refs),
        "ref_chars": n_chars, "ref_words": n_words,
        "char_errors": c.substitutions + c.deletions + c.insertions,
    }
