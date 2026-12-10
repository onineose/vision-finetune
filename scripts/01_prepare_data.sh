#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python src/download.py
python src/prepare.py pet
python src/prepare.py flowers
