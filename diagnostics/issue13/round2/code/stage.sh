#!/usr/bin/env bash
# Server-side runner for an isolated diagnostic. No Git, service or model edits.
set -euo pipefail
umask 077
src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in
  init)
    : "${CLIP_SNAPSHOT:?pass the preexisting clip-vit-large-patch14 snapshot directory}"
    test -s "$CLIP_SNAPSHOT/vocab.json"
    test -s "$CLIP_SNAPSHOT/merges.txt"
    clip=$(realpath -- "$CLIP_SNAPSHOT")
    project="${MOTION_GEN_ROOT:-$HOME/data/motion-gen}"
    cd "$project"
    set +u
    source outputs/round14_natural_20261214/env.sh
    run=$(bash "${T2M_ROOT:-$HOME/data/T2M}/experiments/run.sh" motion-gen 13 mechanism2)
    mkdir -p "$run"/{raw,logs,tmp/mpl,hy/ckpts}
    for f in "$HYROOT"/*; do
      [[ "${f##*/}" = ckpts ]] || ln -s "$f" "$run/hy/"
    done
    ln -s "$HYROOT/ckpts/Qwen3-8B" "$run/hy/ckpts/Qwen3-8B"
    ln -s "$clip" "$run/hy/ckpts/clip-vit-large-patch14"
    mkdir -p "$run"/{pre,decoded}/{raw,logs,tele,tmp/mpl}
    cp "$src"/*.py "$src"/{viewer.in.html,arms.in.html,contact.in.html,diagonal.in.html,stage.sh} "$run/"
    (cd "$run"; bash stage.sh check)
    printf 'RUN=%s\n' "$run"
    exit ;;
  check|initial|formal|confirm|both|score|legacy|speed|arm6|floor|report) ;;
  *) echo 'stage.sh init|check|initial|formal|confirm|both|score|legacy|speed|arm6|floor|report' >&2; exit 2 ;;
esac
test -s "$src/hy/ckpts/clip-vit-large-patch14/vocab.json" || { echo 'Enter the isolated RUN directory'; exit 2; }
cd "${MOTION_GEN_ROOT:-$HOME/data/motion-gen}"
set +u
source outputs/round14_natural_20261214/env.sh
export M O VP ORIG HY HYC V2P GIT_OPTIONAL_LOCKS=0 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
export HYROOT="$src/hy" PYTHONPATH="$M" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HF_MODELS=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 R8_FUSE=0
export PREV="${PREVIOUS_WAVE_RUN:-}" PRIOR="$src/pre" D="$src/decoded" ISSUE13_TRANSPORT=1
unset WAVE_TEST_MODE R13_TRACE
cd "$M"
test "$(git rev-parse HEAD)" = c77c2a39f81efa7268caf18a783f95c94760f3d7
git diff --quiet HEAD -- round* serve
if [[ "$1" == initial ]]; then export D="$PRIOR" ISSUE13_TRANSPORT=0; fi
export TMPDIR="$D/tmp" MPLCONFIGDIR="$D/tmp/mpl"
for f in "$src"/*.py "$src"/{viewer.in.html,arms.in.html,contact.in.html,diagonal.in.html,stage.sh}; do
    dest="$D/${f##*/}"
    if [[ -e "$dest" ]]; then cmp "$f" "$dest"; else cp "$f" "$dest"; fi
done
run_python() {
    local script="$1"; shift
    "$V2P" -Bu "$D/$script.py" "$@"
}
case "$1" in
  check)
    run_python test_policy
    run_python test_transport
    run_python arm6_run test
    run_python floor_core check
    "$V2P" -B - <<'PY'
from round5.loopback import verify_archive
from round8.pilot import roster
from round14.replay import load
from round11.binding import lock
from round11.packing import COMPUTE
import os,pathlib,json,re
from round1.codec import PARENTS
for template in ["viewer.in.html","arms.in.html","diagonal.in.html"]:
    html = (pathlib.Path(os.environ["D"])/template).read_text()
    parents=json.loads(re.search(r"parents\s*=\s*(\[[^\]]+\])",html).group(1))
    assert parents == [int(x) for x in PARENTS],template
assert verify_archive(pathlib.Path(os.environ['ORIG'])/'code')==72
assert COMPUTE==200 and load()[2]['N01'].shape==(20,201)
assert len(roster()[1])==2 and lock()['stage']=='b18'
print("Inputs and CPU tests OK")
PY
    ;;
  initial)
    run_python common
    run_python driver formal
    run_python audit
    run_python paired ;;
  formal|confirm|both)
    run_python common
    run_python driver "$1" ;;
  score)
    run_python audit
    run_python paired
    run_python confirm
    run_python confirm compare
    run_python seated
    run_python quality ;;
  legacy) run_python legacy all C RT R T ;;
  speed) run_python legacy timing T R RT C ;;
  arm6)
    run_python arm6_run test
    for variant in matched control fresh; do run_python arm6_run "$variant"; done
    run_python arm6_score ;;
  floor)
    run_python floor_core check
    run_python floor_core run C RT R T
    run_python floor_core score
    run_python archive_delta
    run_python diagonal
    (cd "$HYROOT"
     export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$HYROOT:$M:$D"
     "$HY" -Bu "$D/old_surface.py"
     "$HY" -Bu "$D/contact.py") ;;
  report)
    run_python legacy_metrics
    run_python pack
    run_python publish
    run_python verify "$D/release" ;;
esac
