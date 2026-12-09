#!/usr/bin/env bash
# Run train.py on a Linux machine with its own graphics card, in place of train_modal.py.
#
#   train_pc.sh start NAME [train.py options]    start a run, or go on with a stopped one
#   train_pc.sh log NAME                         its log so far
#   train_pc.sh stop NAME
#   train_pc.sh models NAME STEPS [SHARES]       e.g. models full 5000,10000 1,0.5
#
# It expects, under $TRAIN_WORK (default ~/train/work), what train_modal.py's `upload` puts
# on the volume: data/studio, data/tlog, code, model.pt, rooms.npz. A copy of the volume
# does: `modal volume get ctc-train /data ~/train/work/`, and so on. $TRAIN_PYTHON (default
# ~/train/env/bin/python) needs torch for the card, numpy, scipy, soxr, soundfile, pyyaml,
# onnx and onnxruntime.
#
# `start` trains as train_modal.py's `start` does unless told otherwise: both folders, the
# rooms, 10,000 steps. Options given after NAME come last, so they win: `--data` and `--mix`
# take folders and shares, `--steps 2000` shortens the run. The run does not end with the
# terminal that started it. Results are left as on the volume: runs/NAME and models/LABEL.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${TRAIN_WORK:-$HOME/train/work}
PY=${TRAIN_PYTHON:-$HOME/train/env/bin/python}
[ $# -ge 2 ] || { sed -n '2,8p' "$0"; exit 2; }
command=$1 name=$2
shift 2
out=$WORK/runs/$name

case $command in
start)
    if [ -f "$out/pid" ] && kill -0 "$(cat "$out/pid")" 2>/dev/null; then
        echo "$name is already running (process $(cat "$out/pid"))"; exit 1
    fi
    mkdir -p "$out"
    cd "$WORK"
    setsid nohup "$PY" -u "$HERE/train.py" train --code code --init model.pt --out "$out" \
        --data data/studio data/tlog --rooms rooms.npz --steps 10000 --batch-seconds 160 \
        --workers "$(($(nproc) - 2))" --check-every 1250 "$@" >>"$out/train.log" 2>&1 </dev/null &
    echo $! >"$out/pid"
    echo "started $name (process $!), log in $out/train.log"
    ;;
log)
    cat "$out/train.log"
    if [ -f "$out/pid" ] && kill -0 "$(cat "$out/pid")" 2>/dev/null; then echo "[running]"; else echo "[not running]"; fi
    ;;
stop)
    # The run is the head of its own process group: stop the loader processes with it.
    kill -- "-$(cat "$out/pid")"
    ;;
models)
    steps=$1 shares=${2:-1}
    for step in ${steps//,/ }; do
        for share in ${shares//,/ }; do
            label=$name-$step checkpoint=$(printf '%s/step_%05d.pt' "$out" "$step")
            if [ "$share" != 1 ]; then
                label=$label-blend$(printf '%02.0f' "$(echo "$share * 100" | bc -l)")
                "$PY" "$HERE/train.py" blend --init "$WORK/model.pt" --checkpoint "$checkpoint" --share "$share" --out "$out/mixed.pt"
                checkpoint=$out/mixed.pt
            fi
            "$PY" "$HERE/train.py" export --code "$WORK/code" --checkpoint "$checkpoint" --to "$WORK/models/$label"
            echo "$WORK/models/$label"
        done
    done
    rm -f "$out/mixed.pt"
    ;;
*)
    sed -n '2,8p' "$0"; exit 2
    ;;
esac
