#!/usr/bin/env bash
# Periodspecialister + replay-finjustering, följt av utvärdering på samma oberoende testdata.
# Startar inget nytt steg efter SPÄRR (GPU:n behövs av andra jobb från 00:00).
set -u
cd "$(dirname "$0")/.."
source env.sh
export TRANSFORMERS_VERBOSITY=error
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SPARR=${SPARR:-2335}
S=results/finetune_split.json
step() {  # step <namn> <kommando...>; hoppar över mellan SPÄRR och 08:00
  local now; now=$(date +%H%M)
  if [ "$now" -ge "$SPARR" ] || [ "$now" -lt 0800 ]; then
    echo "$(date +%T) HOPPAR ÖVER $1 (spärrtid $SPARR–0800)"; return 0; fi
  echo "$(date +%T) START $1"; "${@:2}"; local rc=$?
  echo "$(date +%T) KLAR $1 (exit $rc)"
  if [ $rc -ne 0 ]; then echo "AVBRYTER: $1 misslyckades"; exit $rc; fi
}
P1700="--source frihetstidens_utskottshandlingar_lines:3000 --source bergskollegium_relationer_och_skrivelser_lines:3000"
P1800="--source goteborgs_poliskammare_fore_1900_lines:6000"
REPLAY="--source goteborgs_poliskammare_fore_1900_lines:500 --source frihetstidens_utskottshandlingar_lines:350 --source bergskollegium_relationer_och_skrivelser_lines:350 --source alvsborgs_losen_lines:300 --source trolldomskommissionen_lines:300"

step spec1700    python scripts/finetune.py $P1700 --epochs 2 --save-last --out models/finetuned/swe2-1700
step spec1800    python scripts/finetune.py $P1800 --epochs 2 --save-last --out models/finetuned/swe2-1800
step ood3replay  python scripts/finetune.py --split $S $REPLAY --epochs 6 --out models/finetuned/swe2-ood3-replay
step eval1700    python scripts/evaluate.py --model models/finetuned/swe2-1700 --tag spec1700_full --batch-size 32
step eval1800    python scripts/evaluate.py --model models/finetuned/swe2-1800 --tag spec1800_full --batch-size 32
step evalreplT   python scripts/evaluate.py --model models/finetuned/swe2-ood3-replay --split $S --tag ft_replay_test --batch-size 32
step evalreplF   python scripts/evaluate.py --model models/finetuned/swe2-ood3-replay --tag ft_replay_full --batch-size 32
echo "$(date +%T) ALLT KLART"
