#!/usr/bin/env python
"""Begränsad finjustering av Riksarkivets TrOCR på målarkivens träningsdel.

Avvägningar (små data, låg resursförbrukning, minimal glömska):
  - låg inlärningstakt (1e-5) med uppvärmning och cosinusavtagande
  - få epoker; bästa epok väljs på *valideringsdelen* (aldrig på testdelen)
  - bf16-autocast med fp32-vikter (modellen tränades i bf16)
  - lätt bildaugmentering (liten rotation, skärpa/kontrast) för att motverka överanpassning
  - etiketter = tokenizer(text) = [bos, ..., eos], samma format som originalträningen

Exempel:
  python scripts/finetune.py --out models/finetuned/swe2-ood3 --epochs 8
"""
import argparse
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import ImageEnhance, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from htr import RESULTS  # noqa: E402
from htr.data import decode, load_lines, reviewed_lines, sample_source  # noqa: E402
from htr.metrics import cer_wer  # noqa: E402
from htr.recognizer import DecodeSettings, LineRecognizer, load_trocr  # noqa: E402

# Uppmätt: minskade glömskan från +8 % till +2 % CER och förbättrade målsamlingen något
REPLAY_MIX = ["goteborgs_poliskammare_fore_1900_lines:500", "frihetstidens_utskottshandlingar_lines:350",
              "bergskollegium_relationer_och_skrivelser_lines:350", "alvsborgs_losen_lines:300",
              "trolldomskommissionen_lines:300"]

PROCESSOR_FILES = ["merges.txt", "preprocessor_config.json", "special_tokens_map.json",
                   "tokenizer.json", "tokenizer_config.json", "vocab.json"]


def mask_unsure(labels, offsets, text, sure_words, attn):
    """Sätter -100 (ingen loss) på token som inte ligger helt inom ett säkert ord.
    Slut-token (eos) behålls bara om sista ordet är säkert. Texten har enkla mellanslag."""
    spans, pos = [], 0
    for w in text.split(" "):
        spans.append((pos, pos + len(w))); pos += len(w) + 1
    ok = [spans[k] for k in sure_words if k < len(spans)]
    n = int(attn.sum())                      # antal riktiga token inkl. bos/eos
    labels = labels.clone()
    for j in range(1, n - 1):
        a, b = (int(x) for x in offsets[j])
        if not any(s0 <= a and b <= s1 for s0, s1 in ok):
            labels[j] = -100
    if (len(spans) - 1) not in sure_words:
        labels[n - 1] = -100                  # eos
    return labels


def augment(img, rng):
    if rng.random() < 0.5:
        img = img.rotate(rng.uniform(-1.5, 1.5), expand=True, fillcolor=(255, 255, 255))
    if rng.random() < 0.3:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.7, 1.3))
    if rng.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="models/trocr-base-handwritten-hist-swe-2")
    ap.add_argument("--split", help="målarkivens delning (train/val), t.ex. results/finetune_split.json")
    ap.add_argument("--source", action="append", default=[],
                    help="namn:antal – urval ur data/<namn>/*.parquet (5 %% blir validering)")
    ap.add_argument("--replay", action="store_true",
                    help="blanda in 1 800 rader publika data 1600–1800-tal (mot glömska; se RESULTS.md avsn. 5)")
    ap.add_argument("--reviews", action="store_true",
                    help="ta med färdiggranskade sidor från gränssnittet (var 5:e sida blir validering)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--save-last", action="store_true",
                    help="spara sista epoken i stället för bästa på validering (när valideringsdata "
                         "redan ingått i basmodellens träning och därför inte säger något)")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    train, val = [], []
    if args.split:
        for name, parts in json.loads(Path(args.split).read_text()).items():
            lines = load_lines(name)
            train += [lines[i] for i in parts["train"]]
            val += [lines[i] for i in parts["val"]]
    if args.replay:
        args.source += REPLAY_MIX
    for spec in args.source:
        name, n = spec.rsplit(":", 1)
        lines = sample_source(name, int(n), seed=args.seed)
        n_val = max(10, len(lines) // 20)
        val += lines[:n_val]           # urvalet är slumpat, så de första är ett slumpurval
        train += lines[n_val:]
    if args.reviews:
        lines = reviewed_lines()
        pages = sorted({x["page"] for x in lines})
        val_pages = set(pages[::5]) if len(pages) >= 5 else set()
        train += [x for x in lines if x["page"] not in val_pages]
        # Validering: bara helt säkra rader, och dubbletter (avvikande skrift viktas ×3) räknas en gång
        seen = set()
        for x in lines:
            if x["page"] in val_pages and x["sure_words"] is None and (x["page"], x["idx"]) not in seen:
                seen.add((x["page"], x["idx"])); val.append(x)
    if not train or not val:
        sys.exit("för lite data: ange --split, --source och/eller --reviews (minst 5 granskade sidor)")
    print(f"träning {len(train)} rader, validering {len(val)} rader", flush=True)

    # Förhandsavkoda bilder en gång (små data – ryms gott i RAM)
    train_imgs = [decode(x["image_bytes"]) for x in train]
    val_imgs = [decode(x["image_bytes"]) for x in val]

    rec = LineRecognizer(args.base)  # för processor + utvärdering
    proc = rec.processor
    model = load_trocr(args.base, dtype=torch.float32).cuda()
    model.config.decoder_start_token_id = model.generation_config.decoder_start_token_id
    model.config.pad_token_id = model.generation_config.pad_token_id
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train) / (args.batch_size * args.grad_accum))
    total = steps_per_epoch * args.epochs
    warmup = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))

    def evaluate_val():
        rec.model.load_state_dict(model.state_dict(), strict=False)  # kopiera vikter (fp16)
        hyps = rec.recognize(val_imgs, DecodeSettings(batch_size=32))
        return cer_wer([x["text"] for x in val], hyps)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    history = [{"epoch": 0, **evaluate_val()}]
    print(f"epok 0 (bas): val CER {history[0]['cer']:.4f} WER {history[0]['wer']:.4f}", flush=True)
    best = history[0]["cer"]
    best_epoch = 0
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        running, nb = 0.0, 0
        for b in range(0, len(order), args.batch_size):
            idx = order[b:b + args.batch_size]
            pv = proc(images=[augment(train_imgs[i], rng) for i in idx], return_tensors="pt").pixel_values.cuda()
            tok = proc.tokenizer([train[i]["text"] for i in idx], padding=True, truncation=True,
                                 max_length=256, return_tensors="pt", return_offsets_mapping=True)
            ids = tok.input_ids.cuda()                                   # [bos, text..., eos, pad...]
            start = torch.full_like(ids[:, :1], model.config.decoder_start_token_id)
            dec_in = torch.cat([start, ids[:, :-1]], dim=1)              # [start, bos, text...]
            labels = ids.masked_fill(tok.attention_mask.cuda() == 0, -100)
            labels[:, 0] = -100   # bos ges alltid som prefix vid inferens – ingen loss där
            for row, i in enumerate(idx):   # delvis granskade rader: loss bara på säkra ord
                if train[i].get("sure_words") is not None:
                    labels[row] = mask_unsure(labels[row], tok.offset_mapping[row], train[i]["text"],
                                              train[i]["sure_words"], tok.attention_mask[row])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(pixel_values=pv, decoder_input_ids=dec_in).logits
            # Egen korsentropi UTAN förskjutning: transformers 4.57 faller för VisionEncoderDecoder
            # tillbaka på ForCausalLMLoss, som förskjuter etiketterna ett steg till (fel för enc-dec).
            loss = torch.nn.functional.cross_entropy(
                logits.float().transpose(1, 2), labels, ignore_index=-100) / args.grad_accum
            loss.backward()
            running += loss.item() * args.grad_accum
            nb += 1
            if nb % args.grad_accum == 0 or b + args.batch_size >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        model.eval()
        m = evaluate_val()
        history.append({"epoch": epoch, "train_loss": running / nb, **m})
        print(f"epok {epoch}: loss {running / nb:.4f}  val CER {m['cer']:.4f} WER {m['wer']:.4f} "
              f"({time.time() - t0:.0f} s)", flush=True)
        if args.save_last and epoch == args.epochs:
            best, best_epoch = m["cer"], epoch
            model.save_pretrained(out, safe_serialization=True)
        elif not args.save_last and m["cer"] < best:
            best, best_epoch = m["cer"], epoch
            model.save_pretrained(out, safe_serialization=True)  # bara safetensors

    if best_epoch == 0:
        print("Ingen epok slog basmodellen på validering – ingen modell sparad.")
    for f in PROCESSOR_FILES:
        shutil.copy(Path(args.base) / f, out / f)
    info = {"base": args.base, "split": args.split, "args": vars(args), "best_epoch": best_epoch,
            "best_val_cer": best, "history": history, "train_seconds": round(time.time() - t0),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "n_train": len(train), "n_val": len(val), "torch": torch.__version__}
    (out / "training_info.json").write_text(json.dumps(info, indent=2))
    print(f"bästa epok {best_epoch} (val CER {best:.4f}); {info['train_seconds']} s; topp-VRAM {info['peak_vram_gb']} GB")


if __name__ == "__main__":
    main()
