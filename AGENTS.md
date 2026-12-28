# AGENTS.md – Tyda (lokal HTR för historisk svensk handskrift)

Projektregler för kodagenter. Gemensamma regler finns i `~/.claude/CLAUDE.md`.

## Grundprinciper
- **Allt lokalt.** Inga externa AI-tjänster, inga uppladdningar. `source env.sh` före varje körning
  (sätter `HF_HUB_OFFLINE=1`, `YOLO_OFFLINE=1`, Ultralytics-inställningar i projektet med `sync=false`).
- **Ingen okänd kod.** Ladda aldrig med `trust_remote_code`. Hämta aldrig `handler.py` eller datasetens
  `.py`-laddningsskript. Nya `.pt`-filer (pickle) granskas med `pickletools` innan de laddas
  (se README, "Säkerhet").
- **Textlager hålls isär:** `diplomatic` (maskin, ändras aldrig), `reviewed` (människa),
  `modernized` (regelbaserad, inte källtext), `ai_modern` (AI-läsversion i `ai_modern.json`, inte källtext; siffror kontrolleras). Normalisera aldrig stavning i `diplomatic`.
- **GPU:n kan vara delad** med andra program (t.ex. Ollama). Fråga innan tunga jobb.

## Versioner som måste hållas
- `transformers==4.57.6`. Version 5.x har tre fel i TrOCR: meta-tensor i sinustabellen, tabellen följer
  inte med `.to(device)`, och cross-attention-cachen växer per steg. Uppgradera inte utan att köra om
  `scripts/evaluate.py` och jämföra mot `results/eval/swe2_greedy`.
- `torch==2.14.1+cu130` (från download.pytorch.org/whl/cu130).
- Modell- och datarevisioner låses i `scripts/pins.json`; kontrollsummor i `models/MANIFEST.json`.

## Modeller
- Standard: `models/multicentury-htr-model` (Kansallisarkisto, TrOCR-large). Den tränades i 192×1024 med
  en 384-config, så `LineRecognizer` skickar `interpolate_pos_encoding=True` (`enc_kwargs`).
  Vikterna är konverterade till safetensors. Originalets `pytorch_model.bin` har fel zip-CRC
  (sha256 stämmer med källan) men laddas med `weights_only=True`.
- Lägen: `MODES` i `modes.py` (menyn byggs därifrån via `/api/health`). "Maxkvalitet" (`mode=max`) =
  multicentury + `HTR_COMBINE` (standard nya Svenska lejonet). Radval sker via `models/combine_calibration.json`;
  en ny modell behöver en kurva där (`scripts/combo_calibrate.py … --save`), annars jämförs säkerheten rakt av.
- Nya Svenska lejonet (`swedish-lion-trocr-large-handwritten-char`) är teckenbaserat och läses av
  `ByteLineRecognizer`. Använd inte transformers tokenizer för den: 4.57 kan inte läsa inställningarna, och
  avkodningen lägger falska mellanslag runt å ä ö. Ingen trigramspärr (en token = ett tecken).
- AI-hjälp (`src/htr/assist.py`, `/api/jobs/{id}/ask`): lokal Ollama, standard `gemma4:26b`. Svaren är
  förslag och får aldrig skrivas till `diplomatic`/`reviewed` utan granskarens klick. Vid CUDA-OOM i
  transkriberingen släpper `ModelHolder` (`reader.py`) AI-modellen (`assist.unload`) och försöker igen.
- Segmentering: kompletteringsrader från helsidesmodellen tas med ner till 0,20 (`extra_conf`), men bara
  där ingen annan rad finns. Rensa aldrig överlapp bland ordinarie rader: sneda registerrader överlappar
  i bbox och försvann (122 → 97 rader) när det provades.
- Granskaren kan dra i en rads ändar (`PUT /api/jobs/{id}/lines/{line}/polygon`). Bara den raden läses om; ny
  maskinläsning ersätter `diplomatic`, gamla konturen och läsningen sparas i `ln["history"]`. Var raden godkänd
  utan egen text nollställs godkännandet: ingen har granskat den nya läsningen, så den får inte bli träningsdata. Global förlängning
  av radändar gav sämre CER (README) – använd inte `line_extend` som standard.
- Utskärning för igenkänning: behåll polygon + 4 px. Större utskärning gav sämre CER (README, "Större
  utskärning"). Bara AI-hjälpen får en oklippt omgivningsbild.
- SATRN (`src/htr/satrn.py`): egen PyTorch-implementation. Kräver binarisering och fungerar ojämnt,
  så den används inte. Vikterna är konverterade med vitlistad avpickling (`scripts/convert_satrn.py`).

## Kända egenheter i Riksarkivets TrOCR
- Utan `no_repeat_ngram_size=3` fastnar basmodellen i en loop av bos-token (0 0 0 …).
  `LineRecognizer` ger prefixet `[0, 0]` och förbjuder token 0 (`DecodeSettings.bos_prefix`).
- Finjustering: beräkna korsentropin själv. `VisionEncoderDecoderModel` i 4.57 faller tillbaka på
  `ForCausalLMLoss`, som förskjuter etiketterna ett extra steg.
- `_float_tensor` måste castas till modellens dtype vid fp16/bf16 (`load_trocr`).

## Kommandon
```bash
source env.sh
python scripts/evaluate.py --model models/trocr-base-handwritten-hist-swe-2 --tag NAMN
python scripts/evaluate_pages.py --tag pages_NAMN
python scripts/finetune.py --out models/finetuned/NAMN
python scripts/report.py            # bygger results/RESULTS.md
python -m unittest discover -s tests   # serverns tester: ingen GPU, inga modeller, rör inte data/
python -m htr.reader --server http://127.0.0.1:8090   # bara när webbdelen körs med HTR_READER=external
python -m htr.server --host 127.0.0.1 --port 8090   # kör från src/ eller med PYTHONPATH=src
```

## Tjänst och data
- Webbdelen (`server.py`) får inte importera torch, `pipeline.py` eller `recognizer.py`; ett test kontrollerar det.
  Allt som behöver modeller eller Ollama är en uppgift i kön (`tasks.py`) och utförs av `reader.py`, inbyggt eller
  fristående (`HTR_READER=external`). Ny sorts uppgift: `execute` i `reader.py` + `LANES` i `tasks.py`.
- Olästa sidor ligger i `data/waiting/`. En katalog i `data/sessions/` har alltid `result.json`.
- Skriv filer i `data/` med `_write_text` (hela filen eller inget) och ta `SAVE_LOCK` vid läs–ändra–skriv.
  Ändpunkter som gör tungt arbete är vanlig `def`, inte `async def`, annars står hela tjänsten still.
- Tjänsten körs som user-unit `htr-api` (127.0.0.1:8090), källfil `deploy/htr-api.service`.
  Efter kodändringar: `systemctl --user restart htr-api`. Lyssna inte på LAN utan att fråga.
- `scripts/run_period_experiments.sh` har en tidsspärr för nätter då GPU:n används av annat (justera efter din dator).
- Publika träningsdata (`data/*_lines/`) är stora (3–4 GB per fil). Läs dem med `sample_source`,
  som läser i block, eftersom `pyarrow.take` på hela tabellen ger "offset overflow".
- Konton (`accounts.py`): `LoginGate` stänger allt som inte står i `OPEN_PATHS`. Sidor nås bara via `_job_dir` och
  `_job_dirs`, som kontrollerar ägaren; bygg aldrig sökvägar till `SESSIONS`/`WAITING` direkt i en ändpunkt.
  `owner.txt` = kontots id; saknas den är sidan huvudkontots. Skript som läser `data/sessions/` ska hoppa över
  kataloger med `owner.txt`: andras sidor får inte bli träningsdata utan deras medgivande.
  I webbsidan: använd `api()` i stället för `fetch()`, annars fungerar inte ny inloggning när kakan gått ut.
- Gränser (`limits.py`): ändpunkter som använder läsaren går via `_run` eller `_spend_page`, aldrig `queue.run` direkt.
- Import (`importer.py`): `confidence: null` = importerad rad som Tyda inte läst; kod som räknar med siffran måste klara det.
  `import.xml` i sidans katalog = importerad: aldrig träningsdata (ursprung och villkor är inte kontrollerade).
- Uppladdade bilder och granskningar sparas i `data/sessions/` (det är avsett; användaren och framtida
  användare får ladda upp bilder som sparas). Dokumenten är inte hemliga, men behandlingen ska ske
  lokalt: skicka dem inte till externa tjänster eller AI-API:er utan att fråga användaren.
  Borttagna granskningar flyttas till `data/sessions_deleted/` (papperskorg, töms för hand, används aldrig
  som träningsdata). `folder.txt` = katalog i listan, `context.txt` = granskarens uppgifter om dokumentet.
  Endast rader/ord som granskaren markerat som säkra (`line_status.json`; äldre `review_state.json`
  med `verified: true` = hela sidan) används som träningsdata. Delvis säkra rader maskas per ord.
- Riksarkivets publika `_lines`-data ingick i basmodellens träning. Validering på dem säger
  ingenting, så använd `--save-last` eller oberoende validering.
