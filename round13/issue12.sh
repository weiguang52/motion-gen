#!/usr/bin/env bash
# Issue 12 only. Source the archived R14 env.sh before calling this script.
set -euo pipefail
umask 077
: "${K14:?source the private R14 environment first}"
cd "$(dirname "$0")/.."
export M="$PWD" CUDA_VISIBLE_DEVICES=0
export R8_FUSE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
test "$(git branch --show-current)" = exp/issue12-standing-lower-body
test "$(realpath "$K14")" = "$O/round14_natural_20261214"
test "$#" -eq 3 || { echo "Usage: bash round13/issue12.sh TAG probe|full|bypass 20261213|20261214"; exit 2; }
[[ "$1" =~ ^[a-zA-Z0-9_]+$ && "$3" =~ ^2026121[34]$ ]]
case "$2" in probe|full|bypass) ;; *) exit 2 ;; esac
exec 9>"$O/.issue12_gpu0.lock"
flock -n 9
test "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 19200
export K13="$O/round13_issue12_$1"
mkdir "$K13"
mkdir "$K13/tmp"
export TMPDIR="$K13/tmp" MPLCONFIGDIR="$K13/tmp/mpl"
git diff --quiet c77c2a39 -- round{1,3,4,5,6,7,8,9,10,11,12,14} serve
sha256sum round13/*.py round13/issue12.sh > "$K13/code.sha256"
if [[ "$2" = bypass ]]; then
    cd "$HYROOT"
    "$HY" -Bu - "$3" <<'PY'
import os, sys, torch, importlib
sys.path.insert(0, os.environ["M"])
for i in (1, *range(3, 14)):
    importlib.import_module("round"+str(i))
sys.path.pop(0)
from round1.codec import check
from round13.single import evaluate
check(torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name(), "research GPU only")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
evaluate(int(sys.argv[1]))
PY
else
    "$V2P" -Bu -m round13.issue12 "$2" "$3"
fi
