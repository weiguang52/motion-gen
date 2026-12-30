#!/usr/bin/env bash
# From this checkout with the existing private R13/R14 data environment already sourced.
set -euo pipefail
umask 077
: "${K14:?source the isolated environment first}"
cd "$(dirname "$0")/.."
test "$(realpath "$M")" = "$(pwd -P)"
test "$(realpath "$K14")" = "$O/$(basename "$K14")"
test "$(realpath "$K13")" != "$(realpath "$R13_LOCK")"
test "$CUDA_VISIBLE_DEVICES" = 1
export M OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git diff --quiet 4388b2b26b7193a84b2a9dbe29c48be1282a2473 -- round{1..13} serve
export R14_CV
R14_CV=$("$VP" -B -c 'import cv2,pathlib;print(pathlib.Path(cv2.__file__).resolve().parents[1])')

check_research_gpu() {
    test "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 19200
}

backend14() (
    check_research_gpu
    cd "$HYROOT"
    "$HY" -Bu - "$1" <<'PY'
import importlib, os, runpy, sys
sys.path.insert(0, os.environ["M"])
for i in (1, *range(3, 15)):
    importlib.import_module("round"+str(i))
sys.path.pop(0)
if sys.argv[1] == "audit":
    sys.path.append(os.environ["R14_CV"])
runpy.run_module("round14."+sys.argv[1], run_name="__main__")
PY
)

case "${1:-check}" in
    check)
        CUDA_VISIBLE_DEVICES='' "$VP" -B -m unittest discover -s tests -p 'test_round1[34]*.py'
        exit 0 ;;
    new)
        test ! -e "$K14/neutral.npz"
        test ! -e "$K14/plan.json"
        test ! -e "$K14/Round14_Natural_Demo.html"
        "$V2P" -B -c 'from round14.starts import root; print(root())'
        backend14 neutral
        "$V2P" -Bu -m round14.replay freeze
        for role in r13_20261213 r13_20261214; do
            check_research_gpu
            "$V2P" -Bu -m round14.replay "$role"
        done
        backend14 audit ;;
    verify) backend14 audit ;;
    report) ;;
    *) echo 'usage: bash round14/replay.sh check | new | verify | report' >&2; exit 2 ;;
esac
"$V2P" -Bu -m round14.summary
"$VP" -Bu -m round14.publish
