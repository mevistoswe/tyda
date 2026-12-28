# Tyda – lokal transkribering av svensk handskrift (1600–1900)

> **In English:** Tyda is a fully local web app for transcribing historical Swedish handwriting
> (1600–1900) – church records, accounts, court records. It segments page images into lines, reads
> them with open TrOCR models from the Swedish and Finnish National Archives, and provides a review
> interface where corrections become training data. A local vision-language model (via Ollama)
> helps the reviewer reason about difficult words. No documents leave the computer. Every design
> choice is backed by measurements on independent test data, including the ideas that did not work.
> Requirements: an NVIDIA GPU with 6 GB VRAM gives seconds per page; CPU-only works but takes minutes
> (see "Systemkrav").
> The documentation below is in Swedish.

En helt lokal tjänst som transkriberar handskrivna dokument med Riksarkivets öppna modeller.
Den består av segmentering, radigenkänning, ett REST-API och ett webbgränssnitt för granskning.
Inga dokument lämnar datorn.

Fullständiga mätresultat finns i [`results/RESULTS.md`](results/RESULTS.md). Filen genereras av
`scripts/report.py` från sparade körningar.

## Installation

Kräver Linux, Python 3.12, ca 15 GB disk för miljön och modellerna och helst ett NVIDIA-kort med minst 4 GB
grafikminne (CPU fungerar, men ca 10 gånger långsammare).

```bash
git clone <repo> tyda && cd tyda
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cu130
python3 -I scripts/download.py --service-only   # tjänstens modeller (ca 8 GB), låsta commits + sha256
# (utan --service-only hämtas även jämförelsemodeller och testdata, flera GB)
source env.sh
python scripts/convert_bin.py            # multicentury: pytorch_model.bin → model.safetensors
python scripts/convert_satrn.py          # valfritt (SATRN används inte i tjänsten)
```

AI-hjälpen är valfri och kräver [Ollama](https://ollama.com) med en bildspråkmodell
(standard `gemma4:26b`, ca 11 GB grafikminne): `ollama pull gemma4:26b`. Adress och modell sätts i
`env.local.sh` (kopiera `env.local.sh.example`).

## Starta

```bash
source env.sh                                   # offline-läge, ingen telemetri, PYTHONPATH
python -m htr.server --host 127.0.0.1 --port 8090
```
Öppna **http://127.0.0.1:8090**. Som systemd-tjänst på användarnivå: se `deploy/htr-api.service`.

```bash
systemctl --user status htr-api        # status
systemctl --user restart htr-api       # efter kodändringar
journalctl --user -u htr-api -f        # loggar
```

Den finjusterade modellen används med `HTR_MODEL=models/finetuned/swe2-ood3 python -m htr.server …`
(se "Vilken modell ska användas?" nedan).

## Systemkrav

Uppmätt 2026-12-14 på ett uppslag ur en kyrkoräkning (5752×4776 px, 139 rader) med standardmodellen
multicentury. Tiden är för hela uppslaget: segmentering och igenkänning, modellerna redan laddade.

| Dator | "Snabb" | "Maxkvalitet" (då med swe-2) | Minne |
|---|---|---|---|
| NVIDIA RTX 3060 12 GB | **ca 6 s** | ca 8 s | grafikminne ca 3,7 GB (Snabb) / 4,3 GB (Max), RAM ca 5 GB |
| Bara processor, Ryzen 9 7900 (12 kärnor) | ca 1 min 45 s | ca 2 min 35 s | RAM ca 5 GB (Snabb) / 7 GB (Max) |

Alla lägen, mätta 2026-12-28 på samma uppslag och RTX 3060 (`torch`-reserverat
grafikminne utan CUDA-kontexten, med `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`):

| Läge | Modeller | Igenkänning | Grafikminne |
|---|---|---|---|
| Snabb | multicentury | 5,2 s | 2,8 GB |
| Svenska lejonet | nya lejonet | 5,7 s | 2,6 GB |
| swe-2 | swe-2 | 2,4 s | 2,1 GB |
| **Maxkvalitet** | multicentury + nya lejonet | 10,4 s | 3,9 GB |
| Alla tre | multicentury + nya lejonet + swe-2 | 12,3 s | 4,6 GB |

I den övre tabellen är grafikminnet `torch`-reserverat + ca 0,5 GB CUDA-kontext. Rekommendation utifrån mätningarna:

| | Minimum | Rekommenderat |
|---|---|---|
| Grafikkort | inget (processor fungerar, men en sida tar minuter) | NVIDIA med **6 GB** grafikminne eller mer |
| RAM | 8 GB | 16 GB |
| Disk | ca 15 GB (Python-miljön ca 6,5 GB + modellerna ca 8 GB, `download.py --service-only`) | ca 30 GB med testdata för mätningarna |
| AI-hjälpen (valfri) | – | ytterligare ca 11 GB grafikminne för `gemma4:26b`; på ett 12 GB-kort släpps AI-modellen automatiskt när en sida ska transkriberas |

Med processor går tiden ungefär linjärt med antalet kärnor (uppskattning, en dator mätt). AMD-grafikkort
och Apple Silicon är inte provade. `HTR_DEVICE=cpu` tvingar processorläge.

### Layout: löptext och register

Väljs per sida (`layout=auto|text|table`):
- **Löptext:** läses region för region, med spalter vänster till höger, uppslag vänster sida först.
- **Register/tabell** (kyrkoböcker, räkenskaper, mantalslängder): alla radfragment på samma höjd
  bildar *en* rad som läses över hela sidan. I gränssnittet visas raden som en bildremsa med ett
  fält per kolumn. I exporten skiljs fälten med tab, så att texten kan klistras in i ett kalkylark.
- **Automatiskt:** registerläge om minst 30 % av fragmenten delar rad med andra och de smalare
  fragmenten typiskt är under halva bredden av radens bredaste. Alla 39 Jönköpingssidor (löptext)
  klassas som löptext.
- Bokryggen hittas där minst antal rader korsar, i stället för exakt mitt på bilden.
- Rader som regionmodellen missar, till exempel smala registerkolumner, fångas av radmodellen för
  helsidor och läggs till. För sådana kompletteringsrader räcker säkerheten 0,20 (annars 0,30), men
  bara där ingen annan rad finns. På ett räkenskapsuppslag från 1752 gav det 17 nya rader (summor,
  datum, "Flyttes"), samtliga riktig text. På de 39 Jönköpingssidorna blev det samma recall (0,983)
  och 3 fler falska rader bland 1 347.

### Granskningsvyn
- Bilden: **rulla** för att zooma kring pekaren, **dra** för att flytta. Klick på en rad i bilden
  hoppar till fältet och tvärtom.
- **Andra läsningar** (Maxkvalitet och Alla tre; håll pekaren över en läsning för att se modellen): klick provar läsningen i fältet, **↶ ångra** återställer. Ord
  från ett förslag räknas inte som säkra; bara det du själv skriver eller markerar.
- **AI**: fråga en lokal bildspråkmodell om raden (läsning, betydelse, rimlighet). Den ser
  radbilden, maskinläsningarna och tre rader före och efter, samt alla rader du rättat eller markerat som säkra (ogranskad text från resten av sidan gjorde läsningarna sämre i test). Kryssrutan **hela sidan** skickar ändå hela sidan, märkt granskad/maskin. AI:n får två bilder: raden utskuren längs konturen och en oklippt bild med omgivning, eftersom prydnadsversaler sticker ut ur radens kontur (S i "Sängelag" lästes som B utan den). AI:n svarar i fasta fält (Ollamas strukturerade utdata): en enda diplomatisk läsning (exakt som det står), osäkra ord med alternativ separat, betydelse och kommentar. Läsningar med alternativ inbakade (ord/ord) spärras. Svaret skrivs aldrig in automatiskt.
  Om svaret börjar med "Läsning: …" kan den provas i fältet och ångras. Se "AI-hjälp" nedan.

### AI-hjälp: vad den klarar
Modell: `gemma4:26b` via den lokala Ollama-tjänsten (`HTR_LLM_URL`, `HTR_LLM_MODEL`). Bilden lämnar
inte datorn. Uppmätt på fyra svåra rader ur räkenskapen från 1752, utan facit i frågan:

| Modell | Särskilte Inkomster | För Otidigt Sängelag | Flyttat | Flyttes |
|---|---|---|---|---|
| gemma4:26b | rätt | "Otidigt Ängelag" | "Flyttal" | "Blifves" |
| gemma4:12b | "Saffilte inkomfter" | "Otidigt Zangelag" | "Sjöftal" | "Slöftes" |
| qwen3.5:9b | fel, påhittad betydelse | – | – | – |

Den är alltså ett bollplank, inte ett facit. Alla modellerna anger ibland påhittade ordbetydelser
med "låg osäkerhet" (till exempel "flyttal = antal personer som flyttat"). Svaren tar 2–10 s.
gemma4:26b använder upp till ~11 GB VRAM. Om transkriberingen då inte får plats ber tjänsten
Ollama att släppa AI-modellen och försöker igen (uppmätt: lyckas, 12 s för ett uppslag).

### Lär sig modellen av mina rättelser?

Inte automatiskt. Det är ett medvetet val: en modell som ändras i det tysta kan bli sämre utan att
någon märker det. Gör så här i stället:
1. Markera det du är säker på, och spara (Ctrl+S):
   - **hela rader**: ✓-knappen eller **Ctrl+Enter**,
   - **enskilda ord**: klicka på ordet under fältet. Ord du själv skriver in räknas som säkra,
   - **avvikande skrift** (kanslistil, fraktur, prydnadsstil): **Aa**. Sådana rader väger tre gånger
     tyngre i träningen, eftersom de är få. Markeringen görs för hand, eftersom rubriker ofta har
     samma stil som annan text.

   - **svårtolkad** (du har tittat men kan inte läsa raden säkert): **?**. Raden hoppas över av F8 och
     räknas för sig. Den påverkar inte träningen, eftersom bara säkra ord används ändå.

   Procenten vid raden är maskinens säkerhet för sin *egen* läsning. Den ändras inte när du rättar.

   Bara säkra rader och ord används. På delvis säkra rader ger bara de säkra orden träningssignal,
   och övriga ord maskas bort ur förlustfunktionen. **F8** hoppar till nästa tveksamma rad, det vill
   säga en rad med låg säkerhet eller med något ord under 50 % modellsäkerhet.
2. När du har cirka 1 000–2 000 säkra rader (ungefär 20–50 sidor) av samma typ:
   ```bash
   source env.sh
   python scripts/finetune.py --reviews --replay --epochs 6 --out models/finetuned/mina-sidor
   ```
   Var femte sida hålls utanför träningen. Dess helt säkra rader används för validering. `--replay` blandar
   in 1 800 rader allmän data, så att modellen inte glömmer annat material (se RESULTS.md, avsnitt 5).
   Det tar cirka 5–10 minuter och 8,5 GB VRAM. Kör inte mellan 00 och 08.
3. Jämför före och efter med `scripts/evaluate.py` och byt modell (`HTR_MODEL` i tjänstefilen)
   bara om den nya är bättre.

## Modeller och licenser

| Modell (Hugging Face) | Uppgift | Licens | Används |
|---|---|---|---|
| `Kansallisarkisto/multicentury-htr-model` (TrOCR-large, svenska + finska 1500–1900-tal) | radigenkänning | Apache-2.0 | **standard** |
| Riksarkivet `trocr-base-handwritten-hist-swe-2` ("Swedish Lion Libre") | radigenkänning | Apache-2.0 | eget val, ingår i "Alla tre" |
| Riksarkivet `swedish-lion-trocr-large-handwritten-char` ("Swedish Lion", TrOCR-large, teckenbaserad) | radigenkänning | CC-BY-4.0 | eget val, partner i "Maxkvalitet" |
| Riksarkivet `trocr-base-handwritten-hist-swe-1` | radigenkänning (äldre) | ej angiven | jämförelse |
| `yolo26s-handwritten-regions-2` | textregioner | CC-BY-4.0 | ja |
| `yolo26s-handwritten-lines-within-regions-2` | rader i region | CC-BY-4.0 | ja |
| `yolo26s-handwritten-lines-2` | rader på helsida (reserv) | CC-BY-4.0 | ja |
| `yolov9-*-1` | äldre segmentering | AGPL-3.0 | nej (ersatt av yolo26s) |
| `satrn_htr` | radigenkänning (annan arkitektur) | MIT | nej: egen PyTorch-implementation (`src/htr/satrn.py`) fungerar, men kräver binariserade bilder. Med Otsu-binarisering CER 0,36, ojämnt mellan arkiv |
| `rtmdet_*` | segmentering via MMDet | MIT | nej |
| `donut-base-hist-swe` | stycketranskribering | ej angiven | nej: beta, kräver finjustering |

Programvara: Ultralytics (AGPL-3.0) används för YOLO-inferens. AGPL kräver att källkoden lämnas ut
om tjänsten erbjuds *andra* över nätverk. Lokalt bruk påverkas inte. Riksarkivets dataset saknar
licenstagg på Hugging Face. De används här bara lokalt för utvärdering och experiment.

CC-BY-4.0 kräver erkännande: `swedish-lion-trocr-large-handwritten-char` är utvecklad av Riksarkivet
(Swedish National Archives). Segmenteringsmodellerna är utvecklade av Riksarkivet (Swedish National
Archives) med Stockholms stadsarkiv, Kansallisarkisto och Jämtlands läns fornskriftsällskap.

## Resultat i korthet

Allt nedan är uppmätt på `Riksarkivet/eval_htr_out_of_domain_lines`: 19 arkiv och 6 358 rader som
inte ingick i träningen. CER och WER är strikta, utan normalisering av stavning.

| | CER | WER | Tid (6 358 rader) |
|---|---|---|---|
| swe-2, greedy med bos-prefix (tidigare standard) | 0,0954 | 0,297 | 121 s |
| swe-2, modellens egen config (beam 4, **"Noggrann"**) | 0,0934 | 0,295 | 492 s |
| swe-1, greedy | 0,1161 | 0,327 | 130 s |

- Riksarkivets egna värden per arkiv reproduceras med modellens egen config: största avvikelse
  0,0021 CER och medelavvikelse 0,0001. Det bekräftar att förbehandling och mätning är korrekta.
  Med greedy är medelavvikelsen +0,003, och den största är 0,025 för det minsta arkivet (37 rader).
- **Finjusteringsexperimentet** använde 592 rader från tre svåra arkiv (1654, 1871, 1887–1892),
  4 min träning och 8,6 GB VRAM. På den orörda testdelen sjönk CER från 0,172 till **0,118**
  (−31 %), och från 0,168 till 0,118 (−29 %) jämfört med basmodellens starkaste avkodning.
  Alla tre arkiven förbättrades.
- **Priset:** på de 16 arkiv som inte ingick i träningen steg CER från 0,065 till 0,071 (+8 %
  relativt). Ökningen var störst för 1600- och 1700-talsmaterial.
- **Med replay**, där 1 800 rader allmän data blandas in, blev målsamlingen ännu något bättre
  (CER 0,116) och glömskan krympte från +8 % till **+2 %**. Det är det rekommenderade receptet.
- **Modeller och kombinationer** (`scripts/evaluate_combo.py` + `scripts/combo_calibrate.py`).
  Mätt på de 15 arkiv (4 744 rader) som ingen av modellerna tränats på. Undantagna är 1843-1899_mixed_1800,
  som swe-1 uppenbarligen sett, och de tre arkiven från finjusteringen.

  | | CER |
  |---|---|
  | multicentury + nya Svenska lejonet, kalibrerat radval (**"Maxkvalitet"**) | **0,0455** (−11,4 %) |
  | multicentury + nya Svenska lejonet + swe-2 ("Alla tre") | 0,0455 |
  | nya Svenska lejonet | 0,0468 |
  | Kansallisarkisto multicentury (**standard, "Snabb"**) | 0,0514 |
  | swe-2 med strålsökning | 0,0651 |
  | swe-2 | 0,0667 |
  | swe-1 | 0,0844 |
  | SATRN (egen implementation, Otsu-binarisering) | 0,362 |
  | multicentury + swe-2, kalibrerat radval (Maxkvalitet före 2026-12-28) | 0,0501 (−2,5 %) |
  | bästa kombination av enbart Riksarkivet-modeller (3 st) | 0,0635 |
  | facit-val bland alla (övre gräns, kräver facit) | 0,0353 |

  Nya lejonet är mätt 2026-12-28 (`results/eval/combo/calibrated_lion.json`). Tillsammans med multicentury är
  det bättre än multicentury ensam i alla 15 arkiven. swe-2 som tredje modell ändrar inte medelvärdet, men
  ger en läsning till att välja bland. Siffergrupper (1 256 st i alla 19 arkiv) läses rätt av multicentury i
  92,3 %, lejonet 91,3 % och swe-2 85,7 %. På 76 egna säkra rader hade multicentury 0,043 och lejonet 0,085,
  men där utgår facit från multicenturys läsning. Därför är multicentury fortfarande standard.

  multicentury är bättre än swe-2 på **alla 19** testarkiv. Vinsten är jämn, och inget arkiv har
  misstänkt låga fel, vilket talar emot att testdata ingått i dess träning. Det kan dock inte
  uteslutas helt. Kalibrerat radval betyder att varje modells radsäkerhet översätts till
  förväntat teckenfel, med kurvor i `models/combine_calibration.json` som är anpassade med
  2-faldig korsvalidering över arkiven. Därefter väljs den läsning som har lägst förväntat fel.
  Ordvis röstning gav sämre CER.
- **Strålsökning i Maxkvalitet lönar sig inte** (mätt 2026-12-14 med swe-2 som partner, samma 4 744 rader, radvalskurvor
  anpassade per variant med korsvalidering; `results/eval/combo/calibrated_beam.json`):

  | | CER |
  |---|---|
  | multicentury (Snabb) | 0,0514 |
  | multicentury med strålsökning | 0,0506 |
  | multicentury + swe-2 (dåvarande Maxkvalitet) | 0,0501 |
  | multicentury med strålsökning + swe-2 | 0,0494 |
  | båda med strålsökning | 0,0531 (sämre) |

  Bästa varianten ger −1,4 % relativt, men strålsökningen med multicentury tog 765 s för de 6 358
  testraderna (strålsökning är ca 4× långsammare än vanlig läsning, mätt med swe-2) och upp till 6,5 GB VRAM. Strålsökning på båda modellerna gör radvalet
  sämre. Läget "Noggrann" är därför borttaget ur menyn (finns kvar i API:t som `mode=accurate`).
- **Periodspecialister hjälper inte.** En 1700-tals- och en 1800-talsmodell, finjusterade på
  5 700 rader publika data var, gav ±1–3 % på oberoende arkiv från samma sekel, alltså brus.
  I kombination gav de samma resultat som swe-2, så de är borttagna. Riksarkivet såg samma
  sak med SATRN: deras 1800-talsspecialist var sämre på 1800-talstext än den allmänna modellen.
  Basmodellen har redan sett de dataseten, och handstilen varierar mer mellan skrivare och
  arkiv än mellan sekel. Det som hjälper är att anpassa till *samlingen*, med samma skrivare och
  dokumenttyp.
- **Helsidor** (Jönköping, 39 sidor, *in-domain*, alltså ett funktionstest): CER är 0,015 med
  facits radpolygoner och 0,053 med vår automatiska segmentering. Rad-recall är 0,983.

### Vilken modell ska användas?
- **Okänt eller blandat material:** Kansallisarkistos `multicentury` (standard). Den är bäst
  generellt och är tränad även på finländskt material på svenska.
- **Svåra sidor:** "Maxkvalitet". Där läser nya Svenska lejonet också varje rad, och den säkraste läsningen
  väljs. Det tar ungefär dubbelt så lång tid och kräver cirka 4,5 GB VRAM. Den andra läsningen visas
  som "andra läsningar" vid granskningen.
- **Jämföra modellerna på eget material:** "Alla tre" visar alla modellers läsningar rad för rad.
  Varje modell kan också väljas ensam. Menyn visar bara lägen vars modeller är hämtade.
- **En egen, avgränsad samling:** finjustera på 20–50 egna transkriberade sidor
  (`scripts/finetune.py`). Experimentet visar att det ger cirka 30 % färre fel på just den samlingen.
  Använd den finjusterade modellen bara för den samlingen.

### Förlängda radändar? Nej
Mätt 2026-12-14 (multicentury). Segmenteringen klipper ibland av radens sista ord eller siffra
("Anno 174|8"). Att förlänga varje kontur åt sidorna (stannar halvvägs till grannrad på samma höjd,
`extend_ends`, `HTRPipeline(line_extend=…)`) gjorde det sämre:

| | egna säkra rader (67) | Jönköping 39 sidor, automatisk segmentering |
|---|---|---|
| ingen förlängning (standard) | **0,049** | **0,1047** |
| + 0,5 × radhöjd | 0,089 | 0,1060 |
| + 1,0 × radhöjd | 0,107 | 0,1057 |

Extra bläck vid ändarna (slängar, marginalsiffror, mörk bokrygg) ger fler felläsningar än de
avklippta tecknen kostar. Standard är därför ingen förlängning; avklippta radslut får rättas för hand.

### Större utskärning för rubriker? Nej (uppmätt 2026-12-14)
Prydnadsversaler sticker ut ur radens polygon. Men en större utskärning gjorde inte rubrikerna bättre och
vanliga rader klart sämre (`scripts/evaluate_crop.py`, 23 granskade rader varav 5 rubriker/summarader):

| multicentury | rubriker (5) | övriga (18) |
|---|---|---|
| polygon + 4 px (standard) | 0,233 | **0,031** |
| polygon + 16 px | 0,267 | 0,045 |
| rektangel + 25 % radhöjd | 0,250 | 0,118 |
| rektangel + 50 % | 0,450 | 0,285 |

swe-2 visar samma mönster (övriga 0,045 → 0,063 → 0,090 → 0,309). Igenkänningsmodellerna är tränade
på tätt utskurna rader och blir störda av grannraderna. AI-hjälpen får däremot den större bilden, och där
hjälper den: S i "Sängelag" sågs först då. Rubrikerna förbättras i stället genom träning på egna rader
markerade med **Aa**.

## Hela sidan och modern svenska
- **Hela sidan** visar texten i läsordning sida för sida. Register blir en tabell. Kolumnerna räknas
  fram ur var fälten står: breda fält bildar textkolumnen, smala fält (datum, belopp) grupperas efter
  mittpunkt. En post som fortsätter på nästa rad blir en egen tabellrad, eftersom fortsättningsrader inte
  går att skilja säkert från nya poster. Löptext visas som stycken (läsvy, avstavning sammanfogad) eller
  rad för rad.
- **AI-version på modern svenska** (`POST /api/jobs/{id}/ai_modern`): den lokala modellen skriver om
  avsnitt för avsnitt, skriver ut förkortningar och sätter tillägg inom [hakparentes] och osäkra ord
  med [?]. Den sparas i `ai_modern.json`, alltså ett eget lager och aldrig i diplomatic/reviewed.
  Siffrorna kontrolleras automatiskt: saknade eller tillagda tal visas som varning. Uppmätt på
  räkenskapen från 1752: 31 s för uppslaget, och på sida 2 hade AI:n slagit ihop två belopp till
  "70.82", vilket varningen fångade.

## Textlager: källtext och tolkning hålls isär

| Lager | Innehåll | Ändras av |
|---|---|---|
| `diplomatic` | modellens utdata ordagrant: historisk stavning, `¬`-avstavning, förkortningar | aldrig |
| `reviewed` | granskad text, sparad separat (`reviewed.json`) | människa i gränssnittet |
| `modernized` | regelbaserad modernisering (hv→v, w→v, fv→v, …), märkt "inte källtext" | härleds automatiskt |
| `ai_modern` | AI-läsversion på modern svenska (`ai_modern.json`), märkt "inte källtext", siffror kontrollerade | lokal AI, på begäran |

Moderniseringen är deterministisk och använder ingen AI. Siffror, och därmed datum och belopp,
ändras aldrig. Tvetydiga regler har tagits bort: `-dt → -tt` gav till exempel "Gudt" → "Gutt".
PAGE XML-exporten innehåller bara källnära text.

## API

| Metod | Sökväg | Beskrivning |
|---|---|---|
| POST | `/api/login`, `/api/logout`, `/api/password` | `{"name": "…", "password": "…"}`; `{"old": "…", "new": "…"}`. Bara när det finns konton, se "Konton" |
| GET | `/api/me` | om inloggning används och vem som är inloggad |
| GET | `/api/health` | status, modell, valbara lägen (`modes`), om läsaren är ansluten (`reader`), moderniseringsregler |
| POST | `/api/transcribe` | `file`, `mode=fast\|lion\|swe2\|max\|all\|accurate`, `layout=auto\|text\|table`, `two_page=auto\|always\|never` → regioner, läsrader (`rows`), polygoner, text, säkerhet. Med `wait=false`, eller om läsaren inte är ansluten: 202 så fort sidan ligger i kön |
| GET | `/api/jobs/{id}/state` | `waiting`, `reading`, `failed` eller `done`, antal sidor före i kön, felmeddelande |
| POST | `/api/jobs/{id}/retry` | läs en misslyckad sida igen |
| POST | `/api/import` | `file` = zip med PAGE XML och bilder, `folder` (valfritt) → importerade sidor och vilka som inte gick, se "Import" |
| POST | `/api/jobs/{id}/reread` | `{"mode": "fast"}`: Tyda läser en importerad sidas rader; läsningarna blir förslag |
| POST | `/api/transcribe_line` | en utskuren rad |
| GET | `/api/jobs/{id}` | sparat resultat inklusive granskning |
| PUT | `/api/jobs/{id}/review` | `{"lines": {"r2l3": "rättad text"}, "status": {"r2l3": {"status": "partial", "sure": [0, 2], "special_script": false}}}` (status: none, sure eller partial; sure = index för säkra ord). Skicka gärna med `"version"` från `GET /api/jobs/{id}`: har granskningen ändrats sedan dess blir svaret 409 i stället för att ändringen skrivs över |
| POST | `/api/jobs/{id}/ask` | `{"line_id": "r1l16", "question": "…", "text": "…", "context_before": [...], "context_after": [...], "history": [...]}` → svar från den lokala AI-modellen. Sparas inte. |
| POST | `/api/render` | text i läsordning för aktuellt granskningsläge |
| GET | `/api/jobs/{id}/export?format=txt\|json\|pagexml&layer=diplomatic\|reviewed\|modernized` | export |
| POST | `/api/modernize` | `{"lines": [...]}` |

Interaktiv dokumentation finns på `/docs`, som FastAPI serverar lokalt.

## Webbdel och läsare var för sig
Tyda består av två delar med en kö emellan:

- **Webbdelen** (`htr.server`): webbsidan, granskningarna och API:t. Behöver varken grafikkort, modeller eller torch
  (uppmätt cirka 70 MB minne i vila).
- **Läsaren** (`htr.reader`): har modellerna och AI-hjälpen. Hämtar sidor ur kön och lämnar tillbaka texten.

Som standard körs båda i samma process och det finns inget att ställa in. Uppladdade sidor sparas direkt i
`data/waiting/` och flyttas till `data/sessions/` när de är lästa, så en omstart mitt i en läsning tappar ingenting.

De kan också köras som två program, även på olika datorer:

```bash
cp .env.example .env && chmod 600 .env    # fyll i HTR_READER_TOKEN, samma nyckel på båda sidor
source env.sh
HTR_READER=external python -m htr.server                    # webbdelen
python -m htr.reader --server http://127.0.0.1:8090         # läsaren
```

Läsaren ansluter alltid utåt till webbdelen, så inga portar behöver öppnas på datorn med modellerna. Är den
avstängd väntar sidorna i kön. Dör den mitt i en sida läggs sidan tillbaka efter högst en minut, och efter tre
avbrutna försök markeras den som misslyckad. Till en annan dator krävs `https://`.

## Import från Transkribus och liknande tjänster
Exportera **PAGE XML tillsammans med bilderna** som zip och välj **Mina granskningar → Importera…**. Varje sida blir en
granskning med bild, rader, läsordning och text. Zip-filens namn blir katalog.

- Importerad text är inte godkänd och används inte som träningsdata, även om raderna markeras som säkra.
- Raderna är märkta `import` i stället för en procentsiffra. **Läs med Tyda och jämför** lägger Tydas läsning bredvid;
  F8 går då till raderna där läsningarna skiljer sig.
- Originalet sparas som `import.xml`. Taggar (personer, platser, förkortningar, osäkra ord) visas inte i Tyda men finns där.
- Celler i tabeller blir rader i registerlayout, ordnade efter läget på sidan. Text utan läge på sidan kan inte tas med; antalet visas.
- Högst 500 MB och 200 sidor per zip. ALTO stöds inte än. Länkar i filerna hämtas aldrig.

Provat med 39 sidor exporterade från Transkribus (Jönköpings rådhusrätt, 1 310 rader): alla rader kom med.
eScriptorium är bara provat med egentillverkade filer.

## Konton
Utan konton fungerar Tyda utan inloggning, för en person på en dator. När det första kontot skapas krävs
inloggning direkt, utan omstart. Konton skapas i terminalen på datorn med webbdelen; ingen kan registrera sig själv.

```bash
source env.sh
python -m htr.accounts add Anna        # det första blir huvudkonto. Tomt lösenord = ett skapas åt dig
python -m htr.accounts add Bo
python -m htr.accounts list            # även: password NAMN, rename NAMN NYTT, remove NAMN
```

- Var och en ser bara sina egna sidor och kataloger. Huvudkontot äger alla sidor som fanns innan.
- Huvudkontot ser inte andras sidor på webbsidan. Den som sköter datorn kan däremot läsa filerna på disken, där de
  inte är krypterade.
- Andras sidor används aldrig som träningsdata (`owner.txt` i sidans katalog visar att den är någon annans).
- `remove` tar bort kontot men inte sidorna, som ligger kvar i `data/`.
- Inloggningen gäller i 30 dagar. Byte av lösenord loggar ut alla andra webbläsare.
- Tillbaka till läget utan inloggning: flytta undan `data/accounts.json` och starta om. Alla sidor syns då för den
  som kommer åt tjänsten.
- Skript som använder API:t loggar in på `/api/login` och skickar med kakan (`curl -c`/`-b`).

**På internet krävs dessutom en proxy med https framför** (t.ex. Caddy), annars skickas lösenorden i klartext. Den
ska skicka vidare det ursprungliga värdnamnet (`Host`) och `X-Forwarded-Proto`. Ännu saknas ett sätt för användare att
radera sina uppgifter helt.

**Gränser per konto** (gäller inte huvudkontot), ändras i `env.local.sh`:

| Variabel | Standard | Gäller |
|---|---|---|
| `HTR_MAX_PAGES_DAY` | 100 | sidor att läsa per dag |
| `HTR_MAX_AI_DAY` | 300 | AI-frågor, omlästa rader och jämförelser per dag |
| `HTR_MAX_IMPORTS_DAY` | 500 | importerade sidor per dag |
| `HTR_MAX_WAITING` | 20 | sidor i kön samtidigt |
| `HTR_MAX_GB` | 2 | sparade sidor, i GB (papperskorgen räknas inte) |

För alla gäller att uppladdningar stoppas när mindre än 5 GB är ledigt på disken.

## Reproducera

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.lock.txt \
    --extra-index-url https://download.pytorch.org/whl/cu130
python3 -I scripts/download.py           # låsta commits (scripts/pins.json) + sha256-kontroll
python3 -I scripts/extract_seg.py data/jonkopings_radhusratts_och_magistrat_seg data/jonkoping_pages
source env.sh
python scripts/evaluate.py --model models/trocr-base-handwritten-hist-swe-2 --tag swe2_greedy
python scripts/make_split.py && python scripts/finetune.py --out models/finetuned/swe2-ood3
python scripts/evaluate.py --model models/finetuned/swe2-ood3 --split results/finetune_split.json --tag ft_tuned_test
python scripts/evaluate_pages.py --tag pages_swe2
python scripts/report.py
```
Uppdelningen är deterministisk och träningen använder seed 1234. Exakt samma vikter kan inte
garanteras på GPU, men mätvärdena bör ligga inom ±0,002.

## Säkerhet och integritet
- `env.sh` sätter `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `YOLO_OFFLINE` och `YOLO_AUTOINSTALL=false`.
  Ultralytics-inställningarna ligger i projektet med `sync=false`, eftersom standard är `true` och då
  skickas användningsstatistik.
- TrOCR laddas från `safetensors`, som inte kan köra kod. `trust_remote_code` används aldrig, och
  repots `handler.py` hämtas inte.
- YOLO-vikterna är pickle (`.pt`). Innan de laddades granskades de statiskt med `pickletools`:
  de refererar bara till klasser i `torch`, `ultralytics`, `collections.OrderedDict` och `set`.
  Inga `os`-, `subprocess`- eller `eval`-anrop finns.
- Datasetens `.py`-laddningsskript hämtas och körs inte. Tar-arkiv packas upp med `filter="data"`.
- **Inloggning** krävs så fort det finns konton, se "Konton". Utan konton startar tjänsten inte på en annan adress än
  den egna datorn eller med `HTR_ALLOWED_HOSTS`. Sköter en proxy framför inloggningen: `HTR_LOGIN=off`.
- Lösenord sparas som saltade summor (scrypt). Efter tio fel på en kvart får man vänta med det namnet.
- Anrop som ändrar något avvisas om de kommer från en annan webbplats.
- **Bara kända värdnamn godtas** (127.0.0.1, localhost och adressen i `--host`), så att en webbsida du besöker inte
  kan nå tjänsten via ett eget domännamn. Används ett annat namn, t.ex. bakom en proxy eller med `--host 0.0.0.0`:
  `HTR_ALLOWED_HOSTS=tyda.example.se` (kommaseparerat) i `env.local.sh`.
- API:t lyssnar som standard bara på 127.0.0.1. Uppladdningar sparas lokalt i `data/sessions/`.

## Kända begränsningar
- Läsordningen bygger på heuristik: uppslag, spalter eller registerrader, sedan marginalia.
  Ovanliga layouter (korsande text, rader som lutar kraftigt över breda register) kan ge fel
  ordning. Layouten kan väljas manuellt i gränssnittet.
- Rubriker och summarader i kanslistil, fraktur eller med prydnadsversaler (till exempel "Flyttat",
  "Flyttes" och "Särskilte Inkomster", lästa som "Slöftat", "Nylles" och "Därstälte inkomster")
  läses ofta fel. Modellerna är tränade på löpande kurrent. Markera sådana rader med **Aa** när du
  rättat dem.
- Segmenteringen kan ibland ge dubbla eller överlappande rader. Ett NMS-filter testades men
  försämrade CER (0,054 → 0,061) och togs bort.
- Säkerhetsvärdet per rad (medelsannolikhet per token) är en grov indikator och inget felmått.
- Modellerna är tränade på löpande text från 1600–1900. Tryck, tabeller och andra språk fungerar sämre.
- Helsidestestet är in-domain. Oberoende helsidesdata med facit har inte funnits tillgängligt.

## Tekniska fynd (för den som vidareutvecklar)
Se `AGENTS.md`. I korthet: transformers 5.x har tre fel i TrOCR, så projektet är låst till 4.57.6.
Basmodellen fastnar utan trigramspärr i en bos-loop, vilket löses med ett bos-prefix.
`VisionEncoderDecoderModel` i 4.57 beräknar en felaktigt förskjuten loss vid träning.

## Så byggdes projektet

Projektet är mitt: jag har formulerat krav och arbetssätt, testat allt mot egna källor (kyrkoräkningar,
vigselböcker) och fattat besluten utifrån mätningar. Koden är skriven med Claude Code (Anthropic) som
utvecklingsverktyg. Arbetsgången har varit att mäta före varje ändring och behålla bara det som
mätbart blev bättre – därför redovisar README även det som inte fungerade (strålsökning,
periodspecialister, större utskärning, förlängda radändar).

## Licens

Källkoden: **GNU Affero General Public License v3.0** (`LICENSE`). Projektet använder Ultralytics
(AGPL-3.0) för segmenteringen. Erbjuder du tjänsten åt andra över nätverk ska källkoden, med dina
ändringar, finnas tillgänglig för dem. Länken finns i rutan **Om Tyda** (`web/index.html`); har du ändrat
koden ska den peka på din version.

Modellerna ingår inte i repot och har egna licenser (se "Modeller och licenser"):
segmenteringsmodellerna är utvecklade av Riksarkivet (CC-BY-4.0), igenkänningsmodellerna av
Kansallisarkisto respektive Riksarkivet (Apache-2.0).
