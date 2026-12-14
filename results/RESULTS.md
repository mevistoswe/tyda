# Resultat

_Genererad av `scripts/report.py` från `results/eval/*/summary.json`._

## 1. Basmodeller på oberoende testdata (out-of-domain)

Testdata: `Riksarkivet/eval_htr_out_of_domain_lines`, 19 arkiv som inte ingick i modellernas träning, totalt 6 358 rader. Strikt CER/WER: ingen normalisering av stavning, versaler eller skiljetecken.

| Konfiguration | CER (mikro) | WER (mikro) | CER (makro) | WER (makro) | Tid | Topp-VRAM |
|---|---|---|---|---|---|---|
| `swe2_greedy` | 0.0954 | 0.2967 | 0.0967 | 0.3045 | 121 s | 2.88 GB |
| `swe2_greedy_origcfg` | 0.0959 | 0.2977 | 0.0972 | 0.3053 | 129 s | 2.88 GB |
| `swe2_beam4` | 0.0954 | 0.3020 | 0.0967 | 0.3093 | 375 s | 4.97 GB |
| `swe2_original_config` | 0.0934 | 0.2946 | 0.0936 | 0.3015 | 492 s | 4.98 GB |
| `swe1_greedy` | 0.1161 | 0.3265 | 0.1189 | 0.3401 | 130 s | 3.16 GB |

Mikro = alla tecken/ord summerade; makro = medel över arkiven (varje arkiv väger lika).
`greedy` = bos-prefix utan trigramspärr (projektets standard); `origcfg`/`original_config` = modellens egen generation_config (trigramspärr, inget prefix); `beam4` = beam 4 med bos-prefix.

### Per arkiv (CER)

| Arkiv | Rader | `swe2_greedy` | `swe2_greedy_origcfg` | `swe2_beam4` | `swe2_original_config` | `swe1_greedy` | Modellkort swe-2 |
|---|---|---|---|---|---|---|---|
| 1792_R0002231 | 501 | 0.0247 | 0.0246 | 0.0273 | 0.0247 | 0.0313 | 0.0250 |
| 1794-1795_A0068546 | 510 | 0.0311 | 0.0309 | 0.0321 | 0.0303 | 0.0395 | 0.0303 |
| 1843-1899_mixed_1800 | 300 | 0.0447 | 0.0440 | 0.0455 | 0.0439 | 0.0101 | – |
| 1775-1786_A0068551 | 525 | 0.0553 | 0.0552 | 0.0575 | 0.0540 | 0.0648 | 0.0543 |
| 1841_Z0000017 | 470 | 0.0568 | 0.0566 | 0.0607 | 0.0556 | 0.0521 | 0.0555 |
| 1690_A0066756 | 249 | 0.0614 | 0.0628 | 0.0642 | 0.0606 | 0.1049 | 0.0611 |
| 1716_A0017151 | 558 | 0.0665 | 0.0663 | 0.0669 | 0.0647 | 0.0840 | 0.0650 |
| 1824_H0000743 | 260 | 0.0687 | 0.0677 | 0.0747 | 0.0677 | 0.0848 | 0.0674 |
| 1699-1700_C0113233 | 394 | 0.0711 | 0.0699 | 0.0739 | 0.0689 | 0.0932 | 0.0691 |
| 1845-1857_B0000011 | 153 | 0.0713 | 0.0731 | 0.0724 | 0.0708 | 0.0720 | 0.0706 |
| 1812_A0069332 | 69 | 0.0784 | 0.0805 | 0.0758 | 0.0796 | 0.0971 | 0.0793 |
| 1659-1674_R0000568 | 304 | 0.0891 | 0.0890 | 0.0892 | 0.0887 | 0.1181 | 0.0886 |
| 1755-1756_C0112394 | 248 | 0.0963 | 0.0956 | 0.0934 | 0.0913 | 0.1187 | 0.0918 |
| 1723_H0000374 | 378 | 0.1157 | 0.1160 | 0.1244 | 0.1150 | 0.1427 | 0.1140 |
| 1887-1892_A0002409 | 784 | 0.1311 | 0.1320 | 0.1313 | 0.1300 | 0.1272 | 0.1297 |
| 1679_R0002397 | 88 | 0.1526 | 0.1532 | 0.1416 | 0.1418 | 0.2337 | 0.1422 |
| 1871_K0017448 | 331 | 0.1976 | 0.1989 | 0.1929 | 0.1948 | 0.2069 | 0.1945 |
| 1800_C0101725 | 37 | 0.2017 | 0.2017 | 0.1985 | 0.1788 | 0.2110 | 0.1767 |
| 1654_R0001308 | 199 | 0.2233 | 0.2278 | 0.2140 | 0.2175 | 0.3666 | 0.2179 |

## 2. Före/efter finjustering – samma oberoende testdel

Testdelen är sammanhängande block i målarkiven som aldrig användes för träning eller val av epok (20 raders buffert mellan validering och test).

| Arkiv | Testrader | CER före | CER efter | Δ CER | WER före | WER efter |
|---|---|---|---|---|---|---|
| 1654_R0001308 | 79 | 0.2367 | 0.1744 | -0.0623 | 0.5349 | 0.4343 |
| 1871_K0017448 | 145 | 0.1985 | 0.1291 | -0.0695 | 0.4664 | 0.3441 |
| 1887-1892_A0002409 | 372 | 0.1236 | 0.0844 | -0.0392 | 0.3436 | 0.2614 |
| **Totalt** | 596 | **0.1720** | **0.1182** | **-0.0538** | 0.4250 | 0.3255 |

Basmodellen med sin starkaste avkodning (beam 4 + trigramspärr, `ft_base_test_origcfg`) på samma testdel: CER 0.1675, WER 0.4237 – finjusterad greedy: CER 0.1182 (-29 % relativt).

Kontroll utan de 63 testrader vars exakta text även förekommer i träningsdelen (återkommande formler och namn): CER 0.1703 → 0.1188 (-0.0515), WER 0.4203 → 0.3287.

### Glömskekontroll – de 16 arkiv som inte rördes vid träningen

CER (mikro) 0.0654 → 0.0706 (+0.0052); makro 0.0803 → 0.0849. Arkiv som blev mer än 0,002 sämre: 1659-1674_R0000568, 1690_A0066756, 1699-1700_C0113233, 1716_A0017151, 1723_H0000374, 1755-1756_C0112394, 1775-1786_A0068551, 1792_R0002231, 1824_H0000743.

| Arkiv | CER före | CER efter | Δ |
|---|---|---|---|
| 1812_A0069332 | 0.0784 | 0.0693 | -0.0092 |
| 1679_R0002397 | 0.1526 | 0.1474 | -0.0052 |
| 1800_C0101725 | 0.2017 | 0.1975 | -0.0042 |
| 1843-1899_mixed_1800 | 0.0447 | 0.0417 | -0.0030 |
| 1845-1857_B0000011 | 0.0713 | 0.0704 | -0.0009 |
| 1794-1795_A0068546 | 0.0311 | 0.0323 | +0.0012 |
| 1841_Z0000017 | 0.0568 | 0.0582 | +0.0014 |
| 1792_R0002231 | 0.0247 | 0.0277 | +0.0030 |
| 1755-1756_C0112394 | 0.0963 | 0.1004 | +0.0041 |
| 1716_A0017151 | 0.0665 | 0.0706 | +0.0041 |
| 1775-1786_A0068551 | 0.0553 | 0.0597 | +0.0044 |
| 1659-1674_R0000568 | 0.0891 | 0.0982 | +0.0091 |
| 1699-1700_C0113233 | 0.0711 | 0.0820 | +0.0109 |
| 1824_H0000743 | 0.0687 | 0.0804 | +0.0117 |
| 1690_A0066756 | 0.0614 | 0.0735 | +0.0121 |
| 1723_H0000374 | 0.1157 | 0.1483 | +0.0326 |

## 3. Hela sidor: segmentering + igenkänning

Funktionstest på Jönköpings rådhusrätt (helsidor med PAGE-XML-facit). Materialet ingick i Riksarkivets träning – siffrorna visar att kedjan fungerar och vad segmenteringen kostar, inte oberoende kvalitet. *Oracle* = facits radpolygoner; *auto* = vår segmentering.

| Körning | Sidor | CER oracle | CER auto | WER oracle | WER auto | Rad-recall | Rad-precision |
|---|---|---|---|---|---|---|---|
| `pages_swe2` | 39 | 0.0148 | 0.0538 | 0.0541 | 0.1603 | 0.983 | 0.960 |
| `pages_swe2_complement` | 39 | 0.0148 | 0.0533 | 0.0541 | 0.1576 | 0.983 | 0.956 |
| `pages_swe2_pad4` | 39 | 0.0148 | 0.0527 | 0.0541 | 0.1567 | 0.983 | 0.960 |

## 4. Periodspecialister

Specialisterna är finjusterade (2 epoker, lr 1e-5, sista epoken sparad – inget val mot testdata) på 5 700 rader *publika* Riksarkivet-data från ett sekel: 1700-tal = Frihetstidens utskottshandlingar + Bergskollegium; 1800-tal = Göteborgs poliskammare (1850–1900). Testet är samma 19 oberoende arkiv som ovan, grupperade efter arkivets startår.

| Sekel (arkiv, rader) | Bas swe-2 | 1700-talsspecialist | 1800-talsspecialist |
|---|---|---|---|
| 1600-tal (5, 1234) | 0.1279 | 0.1314 (+3 %) | 0.1304 (+2 %) |
| 1700-tal (6, 2720) | 0.0582 | 0.0582 (+0 %) | 0.0579 (-1 %) |
| 1800-tal (8, 2404) | 0.1134 | 0.1144 (+1 %) | 0.1127 (-1 %) |
| **Alla** | 0.0954 | 0.0966 (+1 %) | 0.0956 (+0 %) |

## 5. Finjustering med replay (mot glömska)

Samma 592 målrader som i avsnitt 2, plus 1 800 rader publika Riksarkivet-data spridda över 1600–1800-tal (replay). Bästa epok vald på målarkivens valideringsdel.

| Modell | Målarkivens testdel (CER) | 16 övriga arkiv (CER) |
|---|---|---|
| Bas swe-2 | 0.1720 | 0.0654 |
| Finjusterad utan replay | 0.1182 | 0.0706 |
| Finjusterad med replay | 0.1159 | 0.0667 |
