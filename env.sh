# Källa denna fil före körning:  source env.sh
# Allt körs lokalt: inga nätverksanrop, ingen telemetri.
PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HF_HUB_OFFLINE=1            # Hugging Face: aldrig nätverk, bara lokala filer
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME="$PROJ/.hf"         # ingen delad cache utanför projektet
export YOLO_CONFIG_DIR="$PROJ/.ultralytics"   # Ultralytics-inställningar i projektet
export YOLO_OFFLINE=1              # Ultralytics: inga onlinekontroller/nedladdningar
export YOLO_AUTOINSTALL=false      # Ultralytics: installera aldrig paket automatiskt
export DO_NOT_TRACK=1
export PYTHONNOUSERSITE=1
export PATH="$PROJ/.venv/bin:$PATH"
export PYTHONPATH="$PROJ/src${PYTHONPATH:+:$PYTHONPATH}"
# Lokala inställningar (t.ex. HTR_LLM_URL) i env.local.sh – versionshanteras inte (se env.local.sh.example)
if [ -f "$PROJ/env.local.sh" ]; then source "$PROJ/env.local.sh"; fi
# Nycklar i .env – versionshanteras inte (se .env.example)
if [ -f "$PROJ/.env" ]; then set -a; source "$PROJ/.env"; set +a; fi
