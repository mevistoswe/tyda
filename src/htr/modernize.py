"""Regelbaserad, *ungefärlig* modernisering av äldre svensk stavning.

Det här är ett separat, härlett textlager – aldrig källtext. Reglerna är
deterministiska och dokumenterade nedan (ingen AI, inget gissande). Siffror lämnas
orörda, så datum och belopp ändras aldrig. Namn kan påverkas (t.ex. "Swerige" →
"Sverige"); den diplomatiska texten bevaras alltid oförändrad bredvid.
"""
import re

# (mönster, ersättning, beskrivning) – tillämpas i ordning på varje ord
RULES = [
    (r"w", "v", "w → v"),
    (r"W", "V", "W → V"),
    (r"^([Hh])v", lambda m: "V" if m.group(1) == "H" else "v", "hv- → v- (hvad → vad)"),
    (r"fv", "v", "fv → v (hafva → hava)"),
    (r"ff(?=t)", "f", "fft → ft (effter → efter)"),
    (r"(?<=[a-zåäö])dh$", "d", "-dh → -d (Gudh → Gud)"),
    (r"(?<=[a-zåäö])gh$", "g", "-gh → -g (ordningh → ordning)"),
    (r"^&$", "och", "& → och"),
    (r"ß", "ss", "ß (ligaturen ſs) → ss (Anderßon → Andersson)"),
    (r"ſ", "s", "ſ (långt s) → s"),
]
_compiled = [(re.compile(p), r) for p, r, _ in RULES]
HYPHENS = ("¬", "=", "⸗")


def modernize_word(w: str) -> str:
    if any(ch.isdigit() for ch in w):
        return w
    m = re.match(r"^(\W*)(.*?)(\W*)$", w)
    pre, core, post = m.groups()
    for pat, rep in _compiled:
        core = pat.sub(rep, core)
    return pre + core + post


def modernize_lines(lines: list[str]) -> str:
    """Sammanfogar avstavade ord över radbrytning (¬, =) och moderniserar ordvis."""
    text = ""
    for ln in lines:
        ln = ln.strip()
        if text.endswith(HYPHENS):
            text = text[:-1] + ln
        else:
            text = f"{text} {ln}" if text else ln
    return " ".join(modernize_word(w) for w in text.split())


def describe_rules() -> list[str]:
    return [d for _, _, d in RULES] + ["avstavning (¬ =) vid radslut sammanfogas", "ord med siffror ändras inte"]
