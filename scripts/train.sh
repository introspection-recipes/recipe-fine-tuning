#!/usr/bin/env bash
# Fine-tune Muse Glimmer 30B on out/train.jsonl with the Fireworks cookbook's starter.
#
#   scripts/train.sh prepare            # local and free: validates and renders the file, prints a run id
#   scripts/train.sh launch <run-id>    # billable: starts serverless LoRA SFT; read the printed plan first
#   scripts/train.sh cleanup <run-id>
#
# Needs FIREWORKS_API_KEY (a service-account key) and a cookbook checkout in $FIREWORKS_COOKBOOK
# (git clone https://github.com/fw-ai-external/cookbook; pip install -e ./cookbook/training).
set -euo pipefail

HERE="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
COOKBOOK="${FIREWORKS_COOKBOOK:?set FIREWORKS_COOKBOOK to a cookbook checkout}"
FILE="${HERE}/out/train.jsonl"
: "${FIREWORKS_API_KEY:?set FIREWORKS_API_KEY}"

cd "${COOKBOOK}/training"
case "${1:-}" in
  prepare) python -m examples.sft.muse_glimmer_starter prepare --file "${FILE}" ;;
  launch)  python -m examples.sft.muse_glimmer_starter launch --surface serverless --file "${FILE}" --run-id "${2:?run id from prepare}" ;;
  cleanup) python -m examples.sft.muse_glimmer_starter cleanup --run-id "${2:?run id}" ;;
  *) sed -n 2,9p "$0"; exit 2 ;;
esac
