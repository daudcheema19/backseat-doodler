#!/usr/bin/env bash
# A large teacher, then the browser-sized model that learns from it. Safe to stop and rerun: both carry on.
#   gpu train 230 doodler-v2 -- scripts/improve.sh
cd "$(dirname "$0")/.."
trap 'kill -TERM $child 2>/dev/null; wait $child; exit 0' TERM
run() { .venv-gpu/bin/python -m doodler.train_gpu "$@" & child=$!; wait $child || exit 1; }
run --name teacher --hidden 1024 --layers 3 --batch 1024 --lr 1.5e-3 --minutes 120
run --name v2 --hidden 640 --layers 2 --batch 1024 --minutes 90 --teacher teacher
