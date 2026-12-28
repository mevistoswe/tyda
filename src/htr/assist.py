"""AI-hjälp vid granskning: en lokal bildspråkmodell (Ollama på den här datorn) får se radbilden,
maskinläsningarna och omgivande rader och svarar på granskarens fråga.

Svaren är förslag och förklaringar. De sparas aldrig i något textlager (diplomatic/reviewed);
granskaren väljer själv vad som skrivs in. Uppmätt (2026-12-14, fyra rader ur en räkenskap 1752):
gemma4:26b läste två av fyra svåra ord rätt men angav ibland påhittade ordbetydelser med "låg osäkerhet".
"""
import base64
import io
import json
import os
import re
import urllib.error
import urllib.request

from PIL import Image

# Lokal Ollama (se ~/.claude/CLAUDE.md). Ingen extern tjänst; bilden lämnar inte datorn.
LLM_URL = os.environ.get("HTR_LLM_URL", "http://127.0.0.1:11434").rstrip("/")
LLM_MODEL = os.environ.get("HTR_LLM_MODEL", "gemma4:26b")
LLM_TIMEOUT_S = int(os.environ.get("HTR_LLM_TIMEOUT_S", 300))
# Hur länge Ollama håller modellen i minnet efter senaste frågan. gemma4:26b tar upp till ~11 GB VRAM;
# transkriberingen frigör den själv vid minnesbrist (reader.ModelHolder), så det här är bara ett tak.
LLM_KEEP_ALIVE = os.environ.get("HTR_LLM_KEEP_ALIVE", "5m")

SYSTEM = (
    "Du hjälper en granskare att läsa svensk handskrift från 1600–1900-talet (kyrkböcker, räkenskaper, "
    "domböcker). Du får en bild av EN rad, maskinläsningar av den, omgivande rader och granskarens fråga.\n"
    "- Utgå från bilden. Ogranskad maskinläsning av andra rader kan ha samma fel som den här raden; "
    "granskade rader är däremot pålitliga.\n"
    "- Maskinläsningar har ofta fel på enstaka bokstäver, särskilt versaler.\n"
    "- Gamla handstilar: långt s (ſ) liknar f; versalerna S, D, F, O, B och L kan se lika ut; "
    "prydnadsversaler förekommer i rubriker och summarader.\n"
    "- 'Läsning' är en DIPLOMATISK avskrift som blir träningsdata: exakt de bokstäver som står i bilden, "
    "med skrivarens stavning, även när den ser fel eller ovanlig ut. Modernisera inte, rätta inte stavning "
    "och byt inte ut ett ovanligt ord mot ett känt ord som liknar det (står det 'hwilcket', skriv inte 'vilket'; "
    "står det 'Gudz', skriv inte 'Guds'). Behåll w, fv, hv, dt, qv, dubbelkonsonanter, versaler och "
    "förkortningar som de står; långt s (ſ) skrivs som s, men ligaturen ſs (ser ut som ß) skrivs ß, "
    "som i Riksarkivets avskrifter (Anderßon, deß). Är du osäker på en bokstav: säg vilken.\n"
    "- Svara i JSON-fälten:\n"
    "  lasning: EN enda läsning av hela raden, ord för ord, som den kan skrivas in i avskriften. Aldrig "
    "alternativ, snedstreck, parenteser, 'x/' eller förklaringar i lasning. Välj det mest sannolika för "
    "varje ord, även om du är osäker. Tom sträng om frågan inte gäller läsningen.\n"
    "  osakra_ord: ord i lasning som du är osäker på, vart och ett med andra möjliga läsningar.\n"
    "  betydelse: modern form och innebörd, kort.\n"
    "  kommentar: kort motivering, och svar på granskarens fråga.\n"
    "- Att granskaren är osäker på ett ord betyder inte att lasning ska innehålla flera alternativ; "
    "alternativen hör hemma i osakra_ord.\n"
    "- Hitta aldrig på ordbetydelser. Känner du inte igen ett ord: säg det i kommentar.\n"
    "- Skriv på svenska."
)

# v2 (2026-12-14): mothugg där det är befogat. Granskaren testade att argumentera för en läsning hen visste
# var fel ("och" i stället för "vid"), och v1 bytte direkt med en efterhandskonstruerad motivering.
# Belägg skrivs FÖRE läsningen, så att slutsatsen följer av det modellen beskriver att den ser.
SYSTEM_V2 = SYSTEM.replace(
    "- Svara i JSON-fälten:\n",
    "- Granskaren vill ha mothugg där det är befogat. Om granskaren invänder eller föreslår en annan läsning: "
    "pröva den på nytt mot bilden, men granskarens övertygelse är inget belägg. Byt läsning bara om du kan "
    "peka på konkreta drag i bilden som du missade förut. Annars: behåll din läsning och förklara vilka drag "
    "som talar emot granskarens förslag. Rätt läsning är målet, inte att hålla med. Är bilden verkligen "
    "tvetydig: säg det och ange båda möjligheterna i osakra_ord.\n"
    "- Beskriv bara drag du faktiskt ser (t.ex. i-prick, ögla uppåt eller nedåt, hög stapel, nedstapel, "
    "antal staplar). Hitta inte på drag för att stödja en slutsats.\n"
    "- Svara i JSON-fälten (i denna ordning):\n"
    "  belagg: de avgörande dragen i bilden för de ord som är svåra eller ifrågasatta, ord för ord.\n"
    "  beslut: 'första läsning' (första svaret), 'behåller' eller 'ändrar' (vid följdfråga).\n")
SCHEMA_V2 = {"type": "object", "properties": {"belagg": {"type": "string"},
             "beslut": {"type": "string", "enum": ["första läsning", "behåller", "ändrar"]}}, "required": ["belagg", "beslut"]}
PROMPT_VERSION = os.environ.get("HTR_ASSIST_PROMPT", "v1")   # v2 aktiveras när medhållstestet visat att den är bättre

# Strukturerad utdata (Ollama kontrollerar mot schemat): en läsning, alternativ separat.
SCHEMA = {
    "type": "object",
    "properties": {
        "lasning": {"type": "string"},
        "osakra_ord": {"type": "array", "items": {"type": "object", "properties": {
            "ord": {"type": "string"}, "alternativ": {"type": "array", "items": {"type": "string"}}},
            "required": ["ord", "alternativ"]}},
        "betydelse": {"type": "string"},
        "kommentar": {"type": "string"},
    },
    "required": ["lasning", "osakra_ord", "betydelse", "kommentar"],
}


def _schema():
    if PROMPT_VERSION != "v2":
        return SCHEMA
    props = {**SCHEMA_V2["properties"], **SCHEMA["properties"]}   # belägg och beslut först
    return {"type": "object", "properties": props, "required": SCHEMA_V2["required"] + SCHEMA["required"]}


def _as_text(d: dict) -> str:
    """Svaret som läsbar text (visas i panelen och skickas som historik i följdfrågor)."""
    parts = []
    if d.get("beslut") in ("behåller", "ändrar"):
        parts.append("Beslut: " + ("behåller min läsning" if d["beslut"] == "behåller" else "ändrar min läsning"))
    if d.get("lasning"):
        parts.append(f"Läsning: {d['lasning']}")
    unsure = [f"{u['ord']} → {' / '.join(u['alternativ'])}" for u in d.get("osakra_ord") or []
              if u.get("ord") and u.get("alternativ")]
    if unsure:
        parts.append("Osäkra ord: " + "; ".join(unsure))
    if d.get("belagg"):
        parts.append(f"Belägg i bilden: {d['belagg']}")
    if d.get("betydelse"):
        parts.append(f"Betydelse: {d['betydelse']}")
    if d.get("kommentar"):
        parts.append(f"Kommentar: {d['kommentar']}")
    return "\n\n".join(parts)


def _llm_error(e: Exception) -> str:
    """Begripligt felmeddelande. HTTP 500 från Ollama betyder nästan alltid att modellen inte fick plats
    i grafikminnet (GPU:n kan delas med transkribering och andra program)."""
    if isinstance(e, urllib.error.HTTPError) and e.code == 500:
        return ("AI-modellen kunde inte laddas – troligen är grafikminnet upptaget av ett annat jobb "
                "(t.ex. en pågående mätning eller bildgenerering). Försök igen om en stund.")
    return f"den lokala språkmodellen svarar inte ({LLM_URL}): {e}"


class AssistError(RuntimeError):
    pass


def _png_b64(img: Image.Image, max_size=(1600, 400)) -> str:
    img = img.copy()
    img.thumbnail(max_size)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


# Uppmätt 2026-12-14 (5 svåra rader, gemma4:26b): hela sidans OGRANSKADE maskintext som sammanhang
# gjorde 2 av 5 läsningar sämre (modellen tog över felläsningarna), även med strikt instruktion.
# Med bara två granskade rader som sammanhang lästes "Flyttes" och "Flyttat" rätt. Därför skickas
# bara granskade rader från resten av sidan, plus några ogranskade grannrader.
PAGE_CHARS = 14000   # tak för de granskade raderna i frågan (~4–5k token)


def context_crop(img: Image.Image, bbox, above=0.8, below=0.8, side=0.3) -> Image.Image:
    """Rektangel runt raden utan mask, med marginal i radhöjder. Prydnadsversaler och långa
    stammar sticker ofta ut ur radens polygon och klipps annars bort (t.ex. S i 'Sängelag')."""
    x0, y0, x1, y1 = bbox
    h = y1 - y0
    return img.crop((max(0, int(x0 - side * h)), max(0, int(y0 - above * h)),
                     min(img.width, int(x1 + side * h)), min(img.height, int(y1 + below * h))))


def ask(crop: Image.Image, question: str, reading: str, alternatives: list[dict],
        context_before: list[str], context_after: list[str], document: str,
        history: list[dict] | None = None, reviewed_rows: list[str] | None = None,
        page_rows: list[str] | None = None, wide: Image.Image | None = None) -> dict:
    alts = "; ".join(f"{a['text']} ({'importerad' if a.get('confidence') is None else str(round(a['confidence'] * 100)) + ' %'})"
                     for a in alternatives if a.get("text")) or "–"
    ctx = (f"Rader närmast före (ogranskad maskinläsning): {' / '.join(context_before) or '–'}\n"
           f"Rader närmast efter (ogranskad maskinläsning): {' / '.join(context_after) or '–'}\n")
    if page_rows:   # valbart i gränssnittet: hela sidan, märkt granskad/maskin, aktuell rad med >>
        ctx += ("Hela sidan, rad för rad. [granskad] = rättad eller bekräftad av granskaren (pålitlig); "
                "[maskin] = ogranskad maskinläsning, som ofta har samma fel på återkommande ord. "
                "Använd [maskin]-rader för ämne och sammanhang, inte som belägg för stavning. "
                "Raden i bilden är markerad med >>:\n" + "\n".join(page_rows)[:PAGE_CHARS] + "\n")
    elif reviewed_rows:
        ctx += ("Rader på sidan som granskaren har rättat eller bekräftat (pålitliga; samma ord återkommer "
                "ofta, t.ex. rubriker och summarader). Registerfält skiljs med │:\n"
                + "\n".join(reviewed_rows)[:PAGE_CHARS] + "\n")
    first = (f"Dokument: {document}\n{ctx}"
             f"Nuvarande text för raden i bilden: {reading or '–'}\n"
             f"Maskinläsningar (modellsäkerhet): {alts}")
    msgs = [{"role": "system", "content": SYSTEM_V2 if PROMPT_VERSION == "v2" else SYSTEM},
            {"role": "user", "content": first, "images": [_png_b64(crop)]}]
    if wide is not None:
        msgs[1]["content"] = ("Bild 1: raden utskuren längs sin kontur (höga eller långa bokstäver kan vara "
                              "avklippta). Bild 2: samma rad med omgivning, oklippt; raden ligger i mitten, "
                              "delar av raderna ovanför och under syns i kanterna.\n" + first)
        msgs[1]["images"].append(_png_b64(wide, (1600, 700)))
    for h in (history or [])[-8:]:    # tidigare frågor och svar i samma samtal
        if h.get("role") in ("user", "assistant") and h.get("content"):
            msgs.append({"role": h["role"], "content": str(h["content"])[:4000]})
    msgs.append({"role": "user", "content": question[:2000]})
    body = {"model": LLM_MODEL, "messages": msgs, "stream": False, "think": False, "keep_alive": LLM_KEEP_ALIVE,
            "format": _schema(), "options": {"temperature": 0.2, "num_ctx": 16384}}
    req = urllib.request.Request(f"{LLM_URL}/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=LLM_TIMEOUT_S) as r:
            out = json.load(r)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise AssistError(_llm_error(e)) from e
    raw = (out.get("message") or {}).get("content", "").strip()
    try:
        d = json.loads(raw)
    except json.JSONDecodeError:
        d = {"lasning": "", "osakra_ord": [], "betydelse": "", "kommentar": raw}
    reading = " ".join(str(d.get("lasning") or "").split())
    # Spärr: alternativ inne i läsningen (ord/ord) är inte en läsning; bråk som 13 1/2 är det.
    if re.search(r"[^\W\d_]\s*/\s*[^\W\d_]", reading):
        d["kommentar"] = f"(Modellen gav flera alternativ i läsningen: {reading}) " + str(d.get("kommentar") or "")
        reading = d["lasning"] = ""
    answer = _as_text(d)
    if not answer:
        raise AssistError("tomt svar från språkmodellen")
    return {"answer": answer, "reading": reading, "uncertain": d.get("osakra_ord") or [], "model": LLM_MODEL,
            "decision": d.get("beslut") or "",
            "seconds": round(out.get("total_duration", 0) / 1e9, 1)}


def unload() -> bool:
    """Be Ollama släppa AI-modellen ur GPU-minnet (bara den modell som den här tjänsten använder)."""
    req = urllib.request.Request(f"{LLM_URL}/api/generate",
                                 json.dumps({"model": LLM_MODEL, "keep_alive": 0}).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30):
            return True
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


# --- Läsversion på modern svenska (AI) ------------------------------------------------------------
# Ett eget lager (ai_modern.json), skilt från diplomatic/reviewed och den regelbaserade moderniseringen.
MODERN_SYSTEM = (
    "Du gör en läsversion på modern svenska av en historisk handskriven text (1600–1900-tal) för en nutida "
    "läsare. Det är en tolkning, inte källtext.\n"
    "- Behåll ordning och struktur: i register en post per rad (fälten skilda med |, du får skriva posten "
    "som en läsbar mening eller behålla fälten), i löptext sammanhängande stycken.\n"
    "- Modern stavning och ordföljd. Skriv ut förkortningar och ersätt föråldrade ord med nutida.\n"
    "- Person- och ortnamn behålls exakt som de står.\n"
    "- Siffror, belopp och datum ändras aldrig: samma siffror, samma ordning, inga beräkningar, "
    "inga nya siffror.\n"
    "- Det du lägger till som inte står i texten (underförstådda ord, enhet, förklaring) sätts inom "
    "[hakparentes].\n"
    "- Ord du inte förstår eller som verkar felläst: behåll ordet som det står och skriv [?] efter.\n"
    "- Hitta inte på innehåll. Svara bara med läsversionen, utan inledning eller kommentar."
)
_NUM = re.compile(r"\d+")


def _numbers_diff(src: str, out: str) -> tuple[list[str], list[str]]:
    """Siffergrupper som försvunnit respektive tillkommit (som multimängder)."""
    from collections import Counter
    a, b = Counter(_NUM.findall(src)), Counter(_NUM.findall(out))
    return sorted((a - b).elements(), key=int), sorted((b - a).elements(), key=int)


def modernize_block(title: str, kind: str, lines: list[str], document: str) -> dict:
    src = "\n".join(lines)
    user = (f"Dokument: {document}\nAvsnitt: {title} ({'register, en post per rad' if kind == 'table' else 'löptext'})\n"
            f"Text (diplomatisk avskrift; ¬ = avstavning; [?] kan förekomma):\n{src}")
    body = {"model": LLM_MODEL, "stream": False, "think": False, "keep_alive": LLM_KEEP_ALIVE,
            "messages": [{"role": "system", "content": MODERN_SYSTEM}, {"role": "user", "content": user}],
            "options": {"temperature": 0.2, "num_ctx": 16384, "num_predict": 8192}}
    req = urllib.request.Request(f"{LLM_URL}/api/chat", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=max(LLM_TIMEOUT_S, 900)) as r:
            out = json.load(r)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise AssistError(_llm_error(e)) from e
    text = (out.get("message") or {}).get("content", "").strip()
    missing, added = _numbers_diff(src, text)
    return {"title": title, "kind": kind, "text": text, "missing_numbers": missing, "added_numbers": added,
            "seconds": round(out.get("total_duration", 0) / 1e9, 1)}


# --- Neutral prövning av läsningar ----------------------------------------------------------------
# Mot medhåll: modellen får kandidaterna utan att veta vem som föreslagit vilken, i slumpad ordning,
# utan samtalet, och väljer flera gånger. Uppmätt motiv: i ett samtal bytte gemma4:26b läsning efter
# vad granskaren senast hävdade, även efter att ha lovat att hålla fast vid bilden.
COMPARE_SYSTEM = (
    "Du jämför möjliga läsningar av EN rad svensk handskrift från 1600–1900-talet. Kandidaterna kommer från "
    "olika källor och kan alla vara fel; ingen av dem är facit. Pröva varje kandidat på två sätt:\n"
    "1) Bilden: stämmer bokstavsdragen (i-prickar, öglor uppåt/nedåt, höga staplar, nedstaplar, antal staplar)? "
    "Beskriv bara drag du faktiskt ser.\n"
    "2) Sammanhanget: ger raden mening i dokumentet och bland de omgivande raderna? Ett ord som inte finns "
    "på svenska är osannolikt, men gammal eller ovanlig stavning är inget fel. Ett vanligt ord är inte rätt "
    "bara för att det är vanligt.\n"
    "Välj den kandidat som klarar båda bäst. Bara om ingen kandidat klarar båda: välj 0 och skriv en egen "
    "läsning (diplomatisk, exakt som det står) som gör det.")
COMPARE_SCHEMA = {"type": "object", "properties": {
    "bild": {"type": "string"}, "sammanhang": {"type": "string"},
    "val": {"type": "integer"}, "egen_lasning": {"type": "string"}},
    "required": ["bild", "sammanhang", "val", "egen_lasning"]}


def compare(crop: Image.Image, wide: Image.Image | None, candidates: list[str], document: str,
            runs: int = 3, seed: int = 0, context_before: list[str] | None = None,
            context_after: list[str] | None = None, row_fields: list[str] | None = None,
            examples: list[dict] | None = None, word_stats: list[dict] | None = None) -> dict:
    """examples: [{"image": PIL, "label": str}] – andra rader på sidan från samma hand (tillval)."""
    import random
    cands, seen = [], set()
    for c in candidates:   # samma läsning med olika versaler räknas en gång (rösterna ska inte delas)
        c = " ".join((c or "").split())
        if c and c.lower() not in seen:
            seen.add(c.lower())
            cands.append(c)
    cands = cands[:6]
    if len(cands) < 2:
        raise AssistError("minst två olika läsningar behövs för en jämförelse")
    rng = random.Random(seed)
    votes = {c: 0 for c in cands}
    own, evidence = {}, []
    images = [_png_b64(crop)] + ([_png_b64(wide, (1600, 700))] if wide is not None else [])
    images += [_png_b64(e["image"]) for e in (examples or [])]
    for _ in range(runs):
        order = cands[:]
        rng.shuffle(order)
        listing = "\n".join(f"{i + 1}) {c}" for i, c in enumerate(order))
        intro = ("Bild 1: raden utskuren längs sin kontur. Bild 2: samma rad oklippt med omgivning.\n"
                 if wide is not None else "")
        n0 = 3 if wide is not None else 2
        for i, e in enumerate(examples or []):
            intro += (f"Bild {n0 + i}: en annan rad på samma sida, samma skrivare ({e['label']}). Jämför hur "
                      "skrivaren formar bokstäverna där; den här raden ska inte läsas.\n")
        if row_fields:
            intro += f"Övriga fält i samma rad (t.ex. belopp): {' | '.join(row_fields)}\n"
        if word_stats:
            intro += ("Räknat i sidans övriga text (exakt räkning, men texten är delvis maskinläst och kan ha fel). "
                      "Se om ordet används på samma sätt där som det skulle användas på den här raden:\n")
            for st in word_stats:
                ex = "; ".join(st["examples"]) or "–"
                intro += f"- '{st['word']}': {st['rows']} rader. Exempel: {ex}\n"
        body = {"model": LLM_MODEL, "stream": False, "think": False, "keep_alive": LLM_KEEP_ALIVE,
                "format": COMPARE_SCHEMA, "options": {"temperature": 0.4, "num_ctx": 8192},
                "messages": [{"role": "system", "content": COMPARE_SYSTEM},
                             {"role": "user", "content": f"{intro}Dokument: {document}\n"
                              f"Rader före (ogranskade): {' / '.join(context_before or []) or '–'}\n"
                              f"Rader efter (ogranskade): {' / '.join(context_after or []) or '–'}\n"
                              f"Kandidater för raden i bilden:\n{listing}",
                              "images": images}]}
        req = urllib.request.Request(f"{LLM_URL}/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=LLM_TIMEOUT_S) as r:
                out = json.load(r)
            d = json.loads((out.get("message") or {}).get("content", "") or "{}")
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
            raise AssistError(_llm_error(e)) from e
        k = d.get("val")
        if isinstance(k, int) and 1 <= k <= len(order):
            votes[order[k - 1]] += 1
            evidence.append({"choice": order[k - 1], "evidence": f"Bild: {d.get('bild', '')} Sammanhang: {d.get('sammanhang', '')}"})
        else:
            o = " ".join(str(d.get("egen_lasning") or "").split())
            same = next((c for c in votes if c.lower() == o.lower()), None)
            if same:                  # "egen" läsning som är identisk med en kandidat räknas som röst på den
                votes[same] += 1
            elif o:
                own[o] = own.get(o, 0) + 1
            evidence.append({"choice": o or "(ingen)", "evidence": f"Bild: {d.get('bild', '')} Sammanhang: {d.get('sammanhang', '')}"})
    return {"votes": votes, "own": own, "runs": runs, "evidence": evidence, "model": LLM_MODEL}
