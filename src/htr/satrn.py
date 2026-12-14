"""Riksarkivets SATRN-radläsare (Riksarkivet/satrn_htr, MIT) i ren PyTorch.

Arkitekturen följer MMOCR 1.x (ShallowCNN → SATRNEncoder → NRTRDecoder) enligt modellens
config.py, som bara lästs som text. Vikterna laddas från model.safetensors (se
scripts/convert_satrn.py); varken MMOCR, mmcv eller pickle behövs vid körning.

SATRN läser tecken för tecken med en annan arkitektur än TrOCR. Därför gör den andra fel,
vilket är det som gör den användbar i en kombination.
"""
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

D, HEADS, DK = 512, 8, 64


def sinusoid(n_position: int, d: int) -> torch.Tensor:
    den = torch.tensor([1.0 / np.power(10000, 2 * (j // 2) / d) for j in range(d)], dtype=torch.float32)
    t = torch.arange(n_position).unsqueeze(-1).float() * den.view(1, -1)
    t[:, 0::2] = torch.sin(t[:, 0::2])
    t[:, 1::2] = torch.cos(t[:, 1::2])
    return t


class ConvBN(nn.Module):   # MMCV ConvModule(conv, bn, relu), utan bias
    def __init__(self, cin, cout, k, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, padding=k // 2, bias=False, groups=groups)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class MHA(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_q = nn.Linear(D, HEADS * DK, bias=False)
        self.linear_k = nn.Linear(D, HEADS * DK, bias=False)
        self.linear_v = nn.Linear(D, HEADS * DK, bias=False)
        self.fc = nn.Linear(HEADS * DK, D, bias=False)

    def forward(self, q, k, v, mask=None):
        b, lq, _ = q.shape
        lk = k.shape[1]
        q = self.linear_q(q).view(b, lq, HEADS, DK).transpose(1, 2)
        k = self.linear_k(k).view(b, lk, HEADS, DK).transpose(1, 2)
        v = self.linear_v(v).view(b, lk, HEADS, DK).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.fc(out.transpose(1, 2).reshape(b, lq, HEADS * DK))


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = ConvBN(3, 256, 3)
        self.conv2 = ConvBN(256, 512, 3)

    def forward(self, x):
        x = F.max_pool2d(self.conv1(x), 2)
        return F.max_pool2d(self.conv2(x), 2)


class PosEnc2D(nn.Module):   # Adaptive2DPositionalEncoding
    def __init__(self):
        super().__init__()
        self.register_buffer("h_position_encoder", sinusoid(100, D).t().reshape(1, D, 100, 1))
        self.register_buffer("w_position_encoder", sinusoid(100, D).t().reshape(1, D, 1, 100))
        mk = lambda: nn.Sequential(nn.Conv2d(D, D, 1), nn.ReLU(), nn.Conv2d(D, D, 1), nn.Sigmoid())  # noqa: E731
        self.h_scale, self.w_scale = mk(), mk()

    def forward(self, x):
        _, _, h, w = x.shape
        avg = F.adaptive_avg_pool2d(x, 1)
        return (x + self.h_scale(avg) * self.h_position_encoder[:, :, :h, :]
                + self.w_scale(avg) * self.w_position_encoder[:, :, :, :w])


class LocalFF(nn.Module):   # LocalityAwareFeedforward
    def __init__(self):
        super().__init__()
        self.conv1 = ConvBN(D, 2048, 1)
        self.depthwise_conv = ConvBN(2048, 2048, 3, groups=2048)
        self.conv2 = ConvBN(2048, D, 1)

    def forward(self, x):
        return self.conv2(self.depthwise_conv(self.conv1(x)))


class EncLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.attn = MHA()
        self.feed_forward = LocalFF()

    def forward(self, x, h, w):
        n, hw, c = x.shape
        y = self.norm1(x)
        x = x + self.attn(y, y, y)
        y = self.norm2(x).transpose(1, 2).reshape(n, c, h, w)
        return x + self.feed_forward(y).reshape(n, c, hw).transpose(1, 2)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.position_enc = PosEnc2D()
        self.layer_stack = nn.ModuleList(EncLayer() for _ in range(12))
        self.layer_norm = nn.LayerNorm(D)

    def forward(self, feat):
        feat = self.position_enc(feat)
        n, c, h, w = feat.shape
        x = feat.reshape(n, c, h * w).transpose(1, 2)
        for layer in self.layer_stack:
            x = layer(x, h, w)
        return self.layer_norm(x)


class FF(nn.Module):
    def __init__(self, act):
        super().__init__()
        self.w_1, self.w_2, self.act = nn.Linear(D, 2048), nn.Linear(2048, D), act

    def forward(self, x):
        return self.w_2(self.act(self.w_1(x)))


class DecLayer(nn.Module):
    def __init__(self, act):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
        self.self_attn, self.enc_attn = MHA(), MHA()
        self.mlp = FF(act)

    def forward(self, x, enc, causal):
        y = self.norm1(x)
        x = x + self.self_attn(y, y, y, causal)
        x = x + self.enc_attn(self.norm2(x), enc, enc)
        return x + self.mlp(self.norm3(x))


class Decoder(nn.Module):
    def __init__(self, n_classes, act):
        super().__init__()
        self.trg_word_emb = nn.Embedding(n_classes, D)
        self.register_buffer("position_table", sinusoid(200, D).unsqueeze(0))
        self.layer_stack = nn.ModuleList(DecLayer(act) for _ in range(6))
        self.layer_norm = nn.LayerNorm(D, eps=1e-6)
        self.classifier = nn.Linear(D, n_classes)

    def forward(self, seq, enc):
        L = seq.shape[1]
        x = self.trg_word_emb(seq) + self.position_table[:, :L].to(enc.dtype)
        causal = torch.ones(L, L, dtype=torch.bool, device=seq.device).tril()
        for layer in self.layer_stack:
            x = layer(x, enc, causal)
        return self.classifier(self.layer_norm(x))


class SATRN(nn.Module):
    def __init__(self, n_classes, act):
        super().__init__()
        self.backbone, self.encoder, self.decoder = Backbone(), Encoder(), Decoder(n_classes, act)


class SatrnRecognizer:
    """Samma gränssnitt som LineRecognizer.recognize_detailed (text, radsäkerhet, ordsäkerhet)."""

    W, H = 400, 64
    MEAN = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
    STD = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)

    def __init__(self, model_dir, device=None, dtype=None, act="gelu", max_len=150):
        from safetensors.torch import load_file
        model_dir = Path(model_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = dtype or (torch.float16 if self.device.type == "cuda" else torch.float32)
        chars = (model_dir / "dictionary.txt").read_text(encoding="utf-8").split("\n")
        if chars and chars[-1] == "":
            chars = chars[:-1]
        self.chars = chars
        self.eos = len(chars)            # BOS och EOS är samma token (same_start_end)
        self.pad, self.unk = len(chars) + 1, len(chars) + 2
        sd = load_file(model_dir / "model.safetensors")
        sd = {k.replace("decoder.position_enc.position_table", "decoder.position_table"): v
              for k, v in sd.items() if not k.endswith("num_batches_tracked")}
        self.model = SATRN(len(chars) + 3, nn.GELU() if act == "gelu" else nn.ReLU())
        self.model.load_state_dict(sd, strict=True)
        self.model.to(self.device, self.dtype).eval()
        self.max_len = max_len
        self.name = model_dir.name

    @staticmethod
    def binarize(im: Image.Image) -> Image.Image:
        """Otsu-tröskling. SATRN tränades på binariserade bilder; på färgfoton blir utdata
        nonsens (uppmätt CER 0,92 → 0,065 på 12 rader)."""
        g = np.asarray(im.convert("L"))
        p = np.bincount(g.ravel(), minlength=256).astype(np.float64)
        p /= p.sum()
        w, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
        between = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12)
        t = int(np.argmax(between))
        return Image.fromarray(((g > t) * 255).astype(np.uint8)).convert("RGB")

    def _prep(self, images):
        arr = []
        for im in images:
            im = self.binarize(im).resize((self.W, self.H), Image.BILINEAR)
            a = np.asarray(im, dtype=np.float32)[:, :, ::-1].copy()   # MMOCR läser BGR (OpenCV)
            arr.append(torch.from_numpy(a).permute(2, 0, 1))
        x = (torch.stack(arr) - self.MEAN) / self.STD
        return x.to(self.device, self.dtype)

    @torch.inference_mode()
    def recognize_detailed(self, images, settings=None):
        bs = getattr(settings, "batch_size", 16) if settings else 16
        out = []
        for s in range(0, len(images), bs):
            out += self._batch(images[s:s + bs])
        return out

    def _batch(self, images):
        m = self.model
        enc = m.encoder(m.backbone(self._prep(images)))
        n = enc.shape[0]
        seq = torch.full((n, 1), self.eos, dtype=torch.long, device=self.device)   # start = BOS
        probs = torch.zeros(n, 0, device=self.device)
        done = torch.zeros(n, dtype=torch.bool, device=self.device)
        for _ in range(self.max_len):
            logits = m.decoder(seq, enc)[:, -1].float()
            logits[:, self.pad] = -float("inf")
            p = logits.softmax(-1)
            conf, tok = p.max(-1)
            tok = torch.where(done, torch.full_like(tok, self.pad), tok)
            seq = torch.cat([seq, tok[:, None]], 1)
            probs = torch.cat([probs, conf[:, None]], 1)
            done |= tok == self.eos
            if done.all():
                break
        res = []
        for toks, ps in zip(seq[:, 1:].tolist(), probs.tolist()):
            chars, cps = [], []
            for t, p in zip(toks, ps):
                if t in (self.eos, self.pad):
                    if t == self.eos:
                        cps.append(p)
                    break
                chars.append(self.chars[t] if t < len(self.chars) else "")
                cps.append(p)
            text, clp = "".join(chars), cps
            res.append(self._result(text, chars, clp))
        return res

    @staticmethod
    def _result(raw, chars, cps):
        """Radsäkerhet = geometriskt medel av teckensannolikheterna; ord = lägsta teckensannolikhet."""
        logs = [math.log(max(p, 1e-12)) for p in cps]
        line_conf = math.exp(sum(logs) / len(logs)) if logs else 0.0
        words, cur, cur_p = [], "", []
        for ch, p in zip(chars, cps):
            if ch.isspace():
                if cur:
                    words.append({"t": cur, "c": round(min(cur_p), 3)})
                cur, cur_p = "", []
            else:
                cur += ch; cur_p.append(p)
        if cur:
            words.append({"t": cur, "c": round(min(cur_p), 3)})
        text = " ".join(w["t"] for w in words)
        return {"text": text, "confidence": line_conf, "words": words}
