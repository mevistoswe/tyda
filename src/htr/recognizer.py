"""Radigenkänning med TrOCR (VisionEncoderDecoder), laddad från lokala safetensors."""
import json
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from PIL import Image
from transformers import TrOCRProcessor, ViTImageProcessor, VisionEncoderDecoderModel


def load_trocr(model_dir, dtype=torch.float32) -> VisionEncoderDecoderModel:
    """Laddar TrOCR från lokala safetensors (kräver transformers 4.x, se requirements.in).

    TrOCR:s sinus-positionstabell castas i forward() till samma dtype som bufferten
    `_float_tensor`. Den bufferten finns i checkpointen som fp32 och laddas så även när
    resten av modellen laddas i bf16/fp16, vilket ger "mat1 and mat2 must have the same
    dtype". Vi castar därför bufferten till modellens dtype.
    """
    model = VisionEncoderDecoderModel.from_pretrained(model_dir, local_files_only=True, torch_dtype=dtype)
    emb = getattr(model.decoder.model.decoder, "embed_positions", None)
    if emb is not None and hasattr(emb, "_float_tensor"):
        emb._float_tensor = emb._float_tensor.to(dtype)
    return model


@dataclass
class DecodeSettings:
    num_beams: int = 1          # 1 = greedy (snabbt); 4 = modellens standard
    max_new_tokens: int = 256
    no_repeat_ngram_size: int = 0
    length_penalty: float = 1.0
    batch_size: int = 24
    bos_prefix: bool = True     # se LineRecognizer._prefix


def preset(name: str, batch_size: int = 24) -> DecodeSettings:
    """Uppmätta förval (results/RESULTS.md, 6 358 out-of-domain-rader, swe-2):
    fast     : greedy + bos-prefix                      CER 0.0954, ~2 min/6 358 rader
    accurate : modellens egen config (beam 4, trigramspärr, inget prefix) CER 0.0934, ~4x långsammare
    """
    if name == "accurate":
        return DecodeSettings(num_beams=4, no_repeat_ngram_size=3, length_penalty=2.0,
                              bos_prefix=False, batch_size=max(1, batch_size // 2))
    return DecodeSettings(batch_size=batch_size)


class LineRecognizer:
    def __init__(self, model_dir, device: str | None = None, dtype=torch.float16):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype if self.device == "cuda" else torch.float32
        # local_files_only: ingen nätverksåtkomst; trust_remote_code används aldrig.
        self._load_processor(model_dir)
        self.model = load_trocr(model_dir, dtype=self.dtype).to(self.device).eval()
        # Modeller tränade med annan bildstorlek än kodarens config (t.ex. Kansallisarkistos
        # multicentury: 192×1024 mot 384×384) behöver omskalade positionsvektorer.
        size = self.image_processor.size
        enc_size = self.model.config.encoder.image_size
        self.enc_kwargs = ({"interpolate_pos_encoding": True}
                           if (size.get("height"), size.get("width")) != (enc_size, enc_size) else {})
        self.model.generation_config.use_cache = True
        self.name = str(model_dir)

    def _load_processor(self, model_dir):
        self.processor = TrOCRProcessor.from_pretrained(model_dir, local_files_only=True)
        self.image_processor = self.processor.image_processor

    def _pixels(self, images):
        return self.image_processor(images=images, return_tensors="pt").pixel_values

    def _decode(self, sequences) -> list[str]:
        return self.processor.batch_decode(sequences, skip_special_tokens=True)

    @torch.inference_mode()
    def recognize(self, images: list[Image.Image], s: DecodeSettings = DecodeSettings(),
                  return_scores: bool = False):
        """Returnerar text (och valfritt medelsannolikhet per token, 0–1) per bild.

        Bilderna sorteras på bredd/höjd-kvot så att likartade rader hamnar i samma batch;
        utdata återställs till ursprunglig ordning.
        """
        order = sorted(range(len(images)), key=lambda i: images[i].width / max(images[i].height, 1))
        texts, scores = [None] * len(images), [None] * len(images)
        for start in range(0, len(order), s.batch_size):
            idx = order[start:start + s.batch_size]
            pv = self._pixels([images[i] for i in idx])
            out = self.model.generate(
                pv.to(self.device, self.dtype), num_beams=s.num_beams, **self._prefix(len(idx), s), **self.enc_kwargs,
                max_new_tokens=s.max_new_tokens, no_repeat_ngram_size=s.no_repeat_ngram_size,
                length_penalty=s.length_penalty, early_stopping=s.num_beams > 1,
                output_scores=return_scores, return_dict_in_generate=True)
            dec = self._decode(out.sequences)
            conf = self._confidence(out) if return_scores else [None] * len(idx)
            for j, i in enumerate(idx):
                texts[i], scores[i] = dec[j], conf[j]
        return (texts, scores) if return_scores else texts

    @torch.inference_mode()
    def recognize_detailed(self, images: list[Image.Image], s: DecodeSettings = DecodeSettings()) -> list[dict]:
        """Som recognize, men med säkerhet per rad *och per ord*:
        [{"text": str, "confidence": float, "words": [{"t": ord, "c": säkerhet}, ...]}, ...]

        Ordets säkerhet = sannolikheten för dess *minst* säkra token. Det fångar ett enskilt
        tveksamt tecken, som ett medelvärde skulle dölja.
        """
        order = sorted(range(len(images)), key=lambda i: images[i].width / max(images[i].height, 1))
        res = [None] * len(images)
        eos = self.model.generation_config.eos_token_id
        for start in range(0, len(order), s.batch_size):
            idx = order[start:start + s.batch_size]
            pv = self._pixels([images[i] for i in idx])
            out = self.model.generate(
                pv.to(self.device, self.dtype), num_beams=s.num_beams, **self._prefix(len(idx), s), **self.enc_kwargs,
                max_new_tokens=s.max_new_tokens, no_repeat_ngram_size=s.no_repeat_ngram_size,
                length_penalty=s.length_penalty, early_stopping=s.num_beams > 1,
                output_scores=True, return_dict_in_generate=True)
            dec = self._decode(out.sequences)
            line_conf = self._confidence(out)
            if s.num_beams > 1:
                # Beam search: räkna om tokensannolikheterna med ett framåtpass över den färdiga
                # sekvensen (transition scores med beam_indices blir fel för första steget).
                seq = out.sequences
                logits = self.model(pixel_values=pv.to(self.device, self.dtype), **self.enc_kwargs,
                                    decoder_input_ids=seq[:, :-1]).logits.float()
                logits[..., self.model.generation_config.bos_token_id] = float("-inf")  # som i greedy
                trans = torch.log_softmax(logits, -1).gather(-1, seq[:, 1:, None])[..., 0]
                gen = seq[:, 1:]
            else:
                trans = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
                gen = out.sequences[:, -trans.shape[1]:]
            for j, i in enumerate(idx):
                toks, logp = gen[j].tolist(), trans[j].float()
                end = toks.index(eos) if eos in toks else len(toks)
                res[i] = {"text": dec[j], "confidence": line_conf[j],
                          "words": self._words(toks[:end], logp[:end], dec[j])}
        return res

    def _words(self, toks, logp, text):
        """Grupperar BPE-token till ord (nytt ord vid 'Ġ' = mellanslag) med lägsta tokensannolikhet."""
        tok = self.processor.tokenizer
        pieces = tok.convert_ids_to_tokens(toks)
        groups = []
        for p, lp in zip(pieces, logp.tolist()):
            if p in tok.all_special_tokens:
                continue
            if p.startswith("Ġ") or not groups:
                groups.append([[p], [lp]])
            else:
                groups[-1][0].append(p); groups[-1][1].append(lp)
        raw = [(tok.convert_tokens_to_string(ps).strip(), lps) for ps, lps in groups]
        raw = [(w, lps) for w, lps in raw if w]
        # Avkodaren städar mellanslag ("70 ." → "70."), så slå ihop grupper tills de motsvarar
        # ett ord i den slutliga texten.
        words, k = [], 0
        for target in text.split():
            acc, lps = "", []
            while k < len(raw) and len(acc) < len(target):
                acc += raw[k][0]; lps += raw[k][1]; k += 1
            if acc != target:
                return [{"t": w, "c": None} for w in text.split()]   # ska inte hända
            finite = [x for x in lps if x > -1e30]
            words.append({"t": target, "c": round(float(torch.tensor(min(finite)).exp()) if finite else 0.0, 3)})
        return words

    def _prefix(self, n, s: DecodeSettings) -> dict:
        """Riksarkivets TrOCR tränades med etiketter [bos, text..., eos] och decoder_start=bos,
        så avkodaren såg alltid prefixet [0, 0]. Fritt genererad fastnar den i en loop av
        bos-token (0 0 0 ...), vilket modellens config döljer med no_repeat_ngram_size=3.
        Bättre (mätt: CER 0.1619 mot 0.1639 på 600 rader): ge prefixet [0, 0] explicit och
        förbjud bos därefter. Då behövs ingen trigramspärr som kan blockera riktig text.
        """
        if not s.bos_prefix:
            return {}
        cfg = self.model.generation_config
        start, bos = cfg.decoder_start_token_id, cfg.bos_token_id
        prefix = torch.tensor([[start, bos]] * n, dtype=torch.long, device=self.device)
        return {"decoder_input_ids": prefix, "bad_words_ids": [[bos]]}

    def _confidence(self, out):
        """Geometriskt medel av tokensannolikheterna – en grov kvalitetsindikator."""
        if getattr(out, "sequences_scores", None) is not None:  # beam search: log-sannolikhet
            return [float(torch.exp(x)) for x in out.sequences_scores]
        trans = self.model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)
        gen = out.sequences[:, -trans.shape[1]:]          # genererade token (utan prefix)
        eos = self.model.generation_config.eos_token_id
        res = []
        for toks, row in zip(gen, trans):
            hits = (toks == eos).nonzero()
            end = int(hits[0]) + 1 if len(hits) else len(toks)  # ta med eos, inget efter (utfyllnad)
            row = row[:end].float()
            row = row[torch.isfinite(row)]
            res.append(float(torch.exp(row.mean())) if row.numel() else 0.0)
        return res


class ByteLineRecognizer(LineRecognizer):
    """TrOCR som skriver byte för byte (ByT5-tokenizer): Riksarkivets swedish-lion-trocr-large-handwritten-char.

    Token = byte + 3, men å ä ö Å Ä Ö har egna token. Avkodningen görs här, av två skäl:
    transformers 4.57 kan inte läsa modellens inställningsfiler (sparade med 5.x), och ByT5Tokenizer
    lägger falska mellanslag runt å ä ö. Modellen startar med <bos> och behöver inget prefix.
    """
    SPACE = ord(" ") + 3

    def __init__(self, model_dir, device: str | None = None, dtype=torch.float16):
        super().__init__(model_dir, device=device, dtype=dtype)
        self.model.generation_config.decoder_start_token_id = self.bos
        self.model.generation_config.bos_token_id = self.bos

    def _load_processor(self, model_dir):
        d = Path(model_dir)
        cfg = json.loads((d / "preprocessor_config.json").read_text())
        self.image_processor = ViTImageProcessor.from_dict(cfg.get("image_processor", cfg))
        tok = json.loads((d / "tokenizer_config.json").read_text())
        added = {int(k): v["content"] for k, v in tok["added_tokens_decoder"].items()}
        self.bos = next(k for k, v in added.items() if v == tok["bos_token"])
        self.letters = {k: v for k, v in added.items() if 3 <= k < self.bos}

    def _pixels(self, images):
        return super()._pixels([im.convert("RGB") for im in images])

    def _string(self, toks) -> str:
        raw = b"".join(self.letters[t].encode() if t in self.letters else bytes([t - 3])
                       for t in toks if 3 <= t < self.bos)
        return raw.decode("utf-8", "ignore")   # ofullständiga bytesekvenser kan inte visas

    def _decode(self, sequences):
        eos = self.model.generation_config.eos_token_id
        out = []
        for toks in sequences.tolist():
            toks = toks[:toks.index(eos)] if eos in toks else toks
            out.append(" ".join(self._string(toks).split()))
        return out

    def _words(self, toks, logp, text):
        words, cur, lps = [], [], []
        for t, lp in zip([*toks, self.SPACE], [*logp.tolist(), 0.0]):
            if t != self.SPACE:
                cur.append(t); lps.append(lp)
                continue
            w = self._string(cur)
            if w:
                words.append({"t": w, "c": round(float(torch.tensor(min(lps)).exp()), 3)})
            cur, lps = [], []
        if [w["t"] for w in words] != text.split():
            return [{"t": w, "c": None} for w in text.split()]
        return words

    def _prefix(self, n, s):
        return {}

    def recognize(self, images, s: DecodeSettings = DecodeSettings(), return_scores=False):
        return super().recognize(images, self._settings(s), return_scores)

    def recognize_detailed(self, images, s: DecodeSettings = DecodeSettings()):
        return super().recognize_detailed(images, self._settings(s))

    @staticmethod
    def _settings(s):
        # En token är ett tecken: en trigramspärr skulle förbjuda varje upprepad följd av tre tecken.
        return replace(s, no_repeat_ngram_size=0)


def is_byte_model(model_dir) -> bool:
    f = Path(model_dir) / "tokenizer_config.json"
    return f.exists() and json.loads(f.read_text()).get("tokenizer_class") == "ByT5Tokenizer"


def make_recognizer(model_dir, device: str | None = None):
    """Rätt läsare för modellkatalogen: SATRN (dictionary.txt), teckenbaserad TrOCR (ByT5) eller TrOCR."""
    if (Path(model_dir) / "dictionary.txt").exists():
        from .satrn import SatrnRecognizer
        return SatrnRecognizer(model_dir, device=device)
    return (ByteLineRecognizer if is_byte_model(model_dir) else LineRecognizer)(model_dir, device=device)
