#!/usr/bin/env bash
# Issue 13. Replay only, against the reviewed six-joint proposal.
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../../.." && pwd)
r2="$repo/diagnostics/issue13/round2/code"
cd "${MOTION_GEN_ROOT:-$HOME/data/motion-gen}"
set +u
source outputs/round14_natural_20261214/env.sh
set -u
export O VP ORIG HY HYC V2P GIT_OPTIONAL_LOCKS=0 PYTHONDONTWRITEBYTECODE=1
export M="$repo" PYTHONPATH="$repo" CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 R8_FUSE=0 ISSUE13_TRANSPORT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HF_MODELS=0
unset WAVE_TEST_MODE R13_TRACE
cd "$repo"
git diff --exit-code --quiet c77c2a39f81efa7268caf18a783f95c94760f3d7 -- 'round*' serve
git diff --exit-code --quiet 5afc0e5558abad89d1bd713b6a5036fad2b7cbe0 -- diagnostics/issue13/round2/code
if [[ "$1" == init ]]; then
  : "${CLIP_SNAPSHOT:?set the existing clip-vit-large-patch14 snapshot directory}"
  test -s "$CLIP_SNAPSHOT/merges.txt" && test -s "$CLIP_SNAPSHOT/vocab.json" || exit 2
  rt=$(bash "${T2M_ROOT:-$HOME/data/T2M}/experiments/run.sh" motion-gen 13 rt6check)
  echo "RUN=$rt"
  mkdir -p "$rt"/{hy/ckpts,logs,check/tmp/mpl,evidence}
  for f in "$HYROOT"/*; do
    [[ "${f##*/}" == ckpts ]] || ln -s "$f" "$rt/hy/"
  done
  ln -s "$HYROOT/ckpts/Qwen3-8B" "$rt/hy/ckpts/Qwen3-8B"
  ln -s "$(realpath -- "$CLIP_SNAPSHOT")" "$rt/hy/ckpts/clip-vit-large-patch14"
  cp "$r2"/*.py "$rt/check/"
  (cd "$rt/check"; sha256sum -- *.py > "$rt/scripts.sha256")
else
  : "${RUN:?supply the isolated rt6check directory}"
  rt=$(realpath -- "$RUN")
fi
[[ "$(basename "$rt")" == *-rt6check-* ]] || exit 2
test -s "$rt/hy/ckpts/clip-vit-large-patch14/vocab.json"
export RUN="$rt" HYROOT="$rt/hy" D="$rt/check"
setup_tmp() {
  export TMPDIR="$D/tmp" MPLCONFIGDIR="$D/tmp/mpl"
  mkdir -p "$MPLCONFIGDIR"
}
setup_tmp
exec 9>"$rt/gpu.lock"
flock -n 9
(cd "$rt/check"; sha256sum --check --quiet ../scripts.sha256)
for f in "$r2"/*.py; do cmp "$f" "$D/${f##*/}"; done
if [[ "$1" == init ]]; then
  "$V2P" -Bu "$D/test_policy.py"
  "$V2P" -Bu "$D/test_transport.py"
  "$V2P" -Bu "$D/arm6_run.py" test
  for v in matched control; do
    cp "$D"/{floor_core,paired}.py "$D/arm6/$v/"
    (cd "$D/arm6/$v"; sha256sum -- *.py > runtime.sha256)
  done
  cmp "$D/transport.py" "$D/arm6/control/transport.py"
fi
export RT6DIR="$rt/check/arm6/matched" RTDIR="$rt/check/arm6/control"
for v in "$RT6DIR" "$RTDIR"; do
  (cd "$v"; sha256sum --check --quiet runtime.sha256)
  for f in "$v"/*.py; do
    [[ "${f##*/}" == transport.py ]] || cmp "$f" "$D/${f##*/}"
  done
done
export D="$RT6DIR"
setup_tmp
(cd "$D"; echo '77587c022f890a3a09842f57ee8f87673dcf90be17d570a8b6842f29ebf59c42  transport.py' | sha256sum -c -)
case "$1" in
  init)
    "$V2P" -Bu "$D/floor_core.py" check
    echo "Ready $rt" ;;
  history)
    "$V2P" -Bu "$D/legacy.py" all RT
    "$V2P" -Bu "$D/floor_core.py" run RT ;;
  references)
    # Rerun the same frozen recipe and the shoulder-only RT on this installation.
    export D="$RTDIR"
    setup_tmp
    for arm in RT C; do
      "$V2P" -Bu "$D/legacy.py" all "$arm"
      "$V2P" -Bu "$D/floor_core.py" run "$arm"
    done ;;
  timing)
    "$V2P" -Bu "$here/timing.py" ;;
  bypass)
    (cd "$HYROOT"; export PYTHONPATH="$HYROOT:$M"; "$HY" -Bu "$here/bypass.py") ;;
  decode)
    (cd "$HYROOT"; export PYTHONPATH="$HYROOT:$M"; "$HY" -Bu "$here/decode.py") ;;
  audit)
    "$V2P" -Bu "$here/history.py" ;;
  units)
    bash "$here/units.sh" ;;
  latency)
    "$V2P" -Bu "$here/timing.py" summarize ;;
  *) echo 'usage: bash replay.sh init|history|references|timing|bypass|decode|audit|units|latency' >&2; exit 2 ;;
esac
