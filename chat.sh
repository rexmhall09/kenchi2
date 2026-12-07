#!/bin/bash
# Chat with Kenchi 2 in the terminal.
#   ./chat.sh [MODEL_DIR] [options]      MODEL_DIR holds model.safetensors, config.json, tokenizer.model
# Without MODEL_DIR, $KENCHI_HF is used. Uses MLX (Apple Silicon,
# much faster) when the Python has it, otherwise Torch; both through run.py. Set KENCHI_PYTHON to
# choose the Python, KENCHI_BACKEND=torch to force Torch. Options go to the runner:
# --show-thinking, --search none, --no-calc, --max-new-tokens N, --no-self-check, --question "...".
cd "$(dirname "$0")"
if [ -n "$1" ] && [ -d "$1" ]; then HF="$1"; shift; else HF="${KENCHI_HF:-}"; fi
if [ -z "$HF" ]; then echo "usage: ./chat.sh MODEL_DIR [options]   (or set KENCHI_HF)" >&2; exit 2; fi
PY="${KENCHI_PYTHON:-python3}"
# One turn loop for both backends (run.py): web_search + calculator in the trained schemas,
# up to two tool rounds then an answer round. KENCHI_BACKEND=torch|mlx|auto.
exec "$PY" run.py --weights "$HF" --backend "${KENCHI_BACKEND:-auto}" "$@"
