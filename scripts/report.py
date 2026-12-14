#!/usr/bin/env python
"""Bygger results/RESULTS.md från sparade utvärderingar (inga siffror skrivs för hand).

Kör:  python scripts/report.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from htr import RESULTS  # noqa: E402
from htr.data import load_lines  # noqa: E402
from htr.metrics import cer_wer  # noqa: E402

EVAL = RESULTS / "eval"
# Riksarkivets egna värden från modellkortet (swe-2, out-of-domain), för reproduktionskontroll
CARD_CER = {"1792_R0002231": .0250, "1794-1795_A0068546": .0303, "1775-1786_A0068551": .0543,
            "1841_Z0000017": .0555, "1690_A0066756": .0611, "1716_A0017151": .0650, "1824_H0000743": .0674,
            "1699-1700_C0113233": .0691, "1845-1857_B0000011": .0706, "1812_A0069332": .0793,
            "1659-1674_R0000568": .0886, "1755-1756_C0112394": .0918, "1723_H0000374": .1140,
            "1887-1892_A0002409": .1297, "1679_R0002397": .1422, "1800_C0101725": .1767,
            "1871_K0017448": .1945, "1654_R0001308": .2179}


def load(tag):
    p = EVAL / tag / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def preds(tag):
    out = {}
    for line in (EVAL / tag / "predictions.jsonl").read_text().splitlines():
        r = json.loads(line)
        out[(r["archive"], r["idx"])] = r
    return out


def f(x):
    return f"{x:.4f}" if x is not None else "–"


def baseline_section(tags):
    sums = {t: load(t) for t in tags if load(t)}
    out = ["## 1. Basmodeller på oberoende testdata (out-of-domain)\n",
           "Testdata: `Riksarkivet/eval_htr_out_of_domain_lines`, 19 arkiv som inte ingick i modellernas "
           "träning, totalt 6 358 rader. Strikt CER/WER: ingen normalisering av stavning, versaler eller skiljetecken.\n",
           "| Konfiguration | CER (mikro) | WER (mikro) | CER (makro) | WER (makro) | Tid | Topp-VRAM |",
           "|---|---|---|---|---|---|---|"]
    for t, s in sums.items():
        out.append(f"| `{t}` | {f(s['total_micro']['cer'])} | {f(s['total_micro']['wer'])} | {f(s['macro_cer'])} "
                   f"| {f(s['macro_wer'])} | {s['seconds']:.0f} s | {s['peak_vram_gb']} GB |")
    out += ["", "Mikro = alla tecken/ord summerade; makro = medel över arkiven (varje arkiv väger lika).",
            "`greedy` = bos-prefix utan trigramspärr (projektets standard); `origcfg`/`original_config` = "
            "modellens egen generation_config (trigramspärr, inget prefix); `beam4` = beam 4 med bos-prefix.", "",
            "### Per arkiv (CER)\n",
            "| Arkiv | Rader | " + " | ".join(f"`{t}`" for t in sums) + " | Modellkort swe-2 |",
            "|---|---|" + "---|" * len(sums) + "---|"]
    first = next(iter(sums.values()))
    for a in sorted(first["per_archive"], key=lambda a: first["per_archive"][a]["cer"]):
        out.append(f"| {a} | {first['per_archive'][a]['lines']} | "
                   + " | ".join(f(s["per_archive"].get(a, {}).get("cer")) for s in sums.values())
                   + f" | {f(CARD_CER.get(a))} |")
    return out


def finetune_section(base_tag, ft_tag, base_full, ft_full, split_path):
    b, ft = load(base_tag), load(ft_tag)
    if not (b and ft):
        return []
    split = json.loads(Path(split_path).read_text())
    bp, fp = preds(base_tag), preds(ft_tag)
    out = ["\n## 2. Före/efter finjustering – samma oberoende testdel\n",
           "Testdelen är sammanhängande block i målarkiven som aldrig användes för träning eller val av epok "
           "(20 raders buffert mellan validering och test).\n",
           "| Arkiv | Testrader | CER före | CER efter | Δ CER | WER före | WER efter |", "|---|---|---|---|---|---|---|"]
    for a in sorted(split):
        x, y = b["per_archive"][a], ft["per_archive"][a]
        out.append(f"| {a} | {x['lines']} | {f(x['cer'])} | {f(y['cer'])} | {y['cer'] - x['cer']:+.4f} | "
                   f"{f(x['wer'])} | {f(y['wer'])} |")
    x, y = b["total_micro"], ft["total_micro"]
    out.append(f"| **Totalt** | {x['lines']} | **{f(x['cer'])}** | **{f(y['cer'])}** | **{y['cer'] - x['cer']:+.4f}** | "
               f"{f(x['wer'])} | {f(y['wer'])} |")

    strong = load("ft_base_test_origcfg")
    if strong:
        z = strong["total_micro"]
        out += ["", f"Basmodellen med sin starkaste avkodning (beam 4 + trigramspärr, `ft_base_test_origcfg`) "
                f"på samma testdel: CER {f(z['cer'])}, WER {f(z['wer'])} – finjusterad greedy: CER {f(y['cer'])} "
                f"({(y['cer'] - z['cer']) / z['cer'] * 100:+.0f} % relativt)."]

    # Robusthet: uteslut testrader vars exakta text också finns i träningsdelen
    refs, bh, fh = [], [], []
    excluded = 0
    for a, parts in split.items():
        lines = load_lines(a)
        train_txt = {lines[i]["text"].strip() for i in parts["train"]}
        for i in parts["test"]:
            if lines[i]["text"].strip() in train_txt:
                excluded += 1
                continue
            refs.append(lines[i]["text"]); bh.append(bp[(a, i)]["hyp"]); fh.append(fp[(a, i)]["hyp"])
    r0, r1 = cer_wer(refs, bh), cer_wer(refs, fh)
    out += ["", f"Kontroll utan de {excluded} testrader vars exakta text även förekommer i träningsdelen "
            f"(återkommande formler och namn): CER {f(r0['cer'])} → {f(r1['cer'])} "
            f"({r1['cer'] - r0['cer']:+.4f}), WER {f(r0['wer'])} → {f(r1['wer'])}."]

    bf, ff = load(base_full), load(ft_full)
    if bf and ff:
        others = [a for a in bf["per_archive"] if a not in split]
        rb = {a: bf["per_archive"][a] for a in others}
        rf = {a: ff["per_archive"][a] for a in others}
        tot = lambda d: sum(v["char_errors"] for v in d.values()) / sum(v["ref_chars"] for v in d.values())
        worse = [a for a in others if rf[a]["cer"] > rb[a]["cer"] + 0.002]
        out += ["", "### Glömskekontroll – de 16 arkiv som inte rördes vid träningen\n",
                f"CER (mikro) {f(tot(rb))} → {f(tot(rf))} ({tot(rf) - tot(rb):+.4f}); "
                f"makro {f(sum(v['cer'] for v in rb.values()) / len(rb))} → "
                f"{f(sum(v['cer'] for v in rf.values()) / len(rf))}. "
                f"Arkiv som blev mer än 0,002 sämre: {', '.join(worse) if worse else 'inga'}.", "",
                "| Arkiv | CER före | CER efter | Δ |", "|---|---|---|---|"]
        for a in sorted(others, key=lambda a: rf[a]["cer"] - rb[a]["cer"]):
            out.append(f"| {a} | {f(rb[a]['cer'])} | {f(rf[a]['cer'])} | {rf[a]['cer'] - rb[a]['cer']:+.4f} |")
    return out


def century(archive):
    return int(archive[:4]) // 100 * 100   # "1755-1756_C0112394" → 1700 (startåret avgör)


def micro(per_archive, names):
    e = sum(per_archive[a]["char_errors"] for a in names)
    n = sum(per_archive[a]["ref_chars"] for a in names)
    return e / n if n else None


def period_section():
    base = load("swe2_greedy")
    models = [("Bas swe-2", "swe2_greedy"), ("1700-talsspecialist", "spec1700_full"),
              ("1800-talsspecialist", "spec1800_full")]
    sums = [(lbl, load(t)) for lbl, t in models if load(t)]
    if len(sums) < 2:
        return []
    by_c = {}
    for a in base["per_archive"]:
        by_c.setdefault(century(a), []).append(a)
    out = ["\n## 4. Periodspecialister\n",
           "Specialisterna är finjusterade (2 epoker, lr 1e-5, sista epoken sparad – inget val mot testdata) "
           "på 5 700 rader *publika* Riksarkivet-data från ett sekel: 1700-tal = Frihetstidens "
           "utskottshandlingar + Bergskollegium; 1800-tal = Göteborgs poliskammare (1850–1900). Testet är "
           "samma 19 oberoende arkiv som ovan, grupperade efter arkivets startår.\n",
           "| Sekel (arkiv, rader) | " + " | ".join(l for l, _ in sums) + " |",
           "|---|" + "---|" * len(sums)]
    for c in sorted(by_c):
        names = by_c[c]
        n = sum(base["per_archive"][a]["lines"] for a in names)
        vals = [micro(sm["per_archive"], names) for _, sm in sums]
        b = vals[0]
        cells = [f(vals[0])] + [f"{f(v)} ({(v - b) / b * 100:+.0f} %)" for v in vals[1:]]
        out.append(f"| {c}-tal ({len(names)}, {n}) | " + " | ".join(cells) + " |")
    allv = [micro(sm["per_archive"], list(base["per_archive"])) for _, sm in sums]
    out.append("| **Alla** | " + " | ".join([f(allv[0])] + [f"{f(v)} ({(v - allv[0]) / allv[0] * 100:+.0f} %)"
                                               for v in allv[1:]]) + " |")
    return out


def replay_section():
    t, r = load("ft_tuned_full"), load("ft_replay_full")
    tt, rt, bt = load("ft_tuned_test"), load("ft_replay_test"), load("ft_base_test")
    if not (t and r and tt and rt and bt):
        return []
    base = load("swe2_greedy")
    split = json.loads((RESULTS / "finetune_split.json").read_text())
    others = [a for a in base["per_archive"] if a not in split]
    out = ["\n## 5. Finjustering med replay (mot glömska)\n",
           "Samma 592 målrader som i avsnitt 2, plus 1 800 rader publika Riksarkivet-data spridda över "
           "1600–1800-tal (replay). Bästa epok vald på målarkivens valideringsdel.\n",
           "| Modell | Målarkivens testdel (CER) | 16 övriga arkiv (CER) |", "|---|---|---|",
           f"| Bas swe-2 | {f(bt['total_micro']['cer'])} | {f(micro(base['per_archive'], others))} |",
           f"| Finjusterad utan replay | {f(tt['total_micro']['cer'])} | {f(micro(t['per_archive'], others))} |",
           f"| Finjusterad med replay | {f(rt['total_micro']['cer'])} | {f(micro(r['per_archive'], others))} |"]
    return out


def pages_section(tags):
    out = []
    for t in tags:
        s = load(t)
        if not s:
            continue
        if not out:
            out = ["\n## 3. Hela sidor: segmentering + igenkänning\n",
                   "Funktionstest på Jönköpings rådhusrätt (helsidor med PAGE-XML-facit). Materialet ingick i "
                   "Riksarkivets träning – siffrorna visar att kedjan fungerar och vad segmenteringen kostar, "
                   "inte oberoende kvalitet. *Oracle* = facits radpolygoner; *auto* = vår segmentering.\n",
                   "| Körning | Sidor | CER oracle | CER auto | WER oracle | WER auto | Rad-recall | Rad-precision |",
                   "|---|---|---|---|---|---|---|---|"]
        o, a = s["oracle_segmentation"], s["auto_segmentation"]
        out.append(f"| `{t}` | {s['pages']} | {f(o['cer'])} | {f(a['cer'])} | {f(o['wer'])} | {f(a['wer'])} "
                   f"| {s['line_recall']:.3f} | {s['line_precision']:.3f} |")
    return out


def main():
    lines = ["# Resultat\n", "_Genererad av `scripts/report.py` från `results/eval/*/summary.json`._\n"]
    lines += baseline_section(["swe2_greedy", "swe2_greedy_origcfg", "swe2_beam4", "swe2_original_config", "swe1_greedy"])
    lines += finetune_section("ft_base_test", "ft_tuned_test", "swe2_greedy", "ft_tuned_full",
                              RESULTS / "finetune_split.json")
    lines += pages_section(sorted(p.name for p in EVAL.glob("pages_*")))
    lines += period_section()
    lines += replay_section()
    (RESULTS / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
