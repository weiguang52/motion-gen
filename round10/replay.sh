#!/usr/bin/env bash
# Use the private server's read-only R5–R9 dependencies; do not target the deployed server.
set -euo pipefail
umask 077
mode=${1:-check}
case "$mode" in check|verify|new) ;; *) echo "usage: bash round10/replay.sh [check|verify|new]" >&2; exit 2 ;; esac
source /home/cxm2/data/motion-gen/outputs/round10_issue10_20261213/env.sh
cd "$M"
test "$(realpath "${BASH_SOURCE[0]}")" = "$M/round10/replay.sh"
for tool in ffmpeg ffprobe;do command -v "$tool" >/dev/null;done
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 "$VP" -B - <<'PY'
from round10.video import backdrop
from round1.codec import check
img=backdrop(dict(key="01_test",line="R10",group="check"),[(0.,120.),(0.,120.)])
check(img.shape==(880,1920,3),"incomplete rendering environment")
print("RENDERER_OK")
PY
test "$CUDA_VISIBLE_DEVICES" = 1
sha256sum --quiet -c "$T/training.sha256" "$Z/recipe.sha256" "$R/locked_source.sha256"
sha256sum --quiet -c "$U/episode.sha256" "$U/paired.sha256" "$U/frozen.sha256" "$U/release.sha256"
sha256sum --quiet -c "$N/locked.sha256" "$N/release.sha256"
seeds=(20261213 20261214)
if [[ "$mode" != new ]]; then
    sha256sum --quiet -c "$J/locked.sha256"
    (
        export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
        "$V2P" -Bu -m unittest discover -s tests -p 'test*.py'
        "$V2P" -BO -m unittest discover -s tests -p 'test_round*.py'
    )
    cpu10 data
    for s in "${seeds[@]}"; do
        "$V2P" -Bu -m round10.bridge "r10_$s" --dry
    done
    if [[ "$mode" == verify ]]; then
        sha256sum --quiet -c "$J/release.sha256"
        cpu10 integrity
    fi
    echo "ROUND10_OK $mode"
    exit 0
fi

# Explicit new run only. Never overwrite the reference builds, selection or scores.
free6
test "$(df --output=avail -B1 "$J" | tail -n1)" -gt 12884901888
export J="$(dirname "$J")/round10_repeat_$(date +%Y%m%d_%H%M%S)_$$"
mkdir "$J"
export TMPDIR="$J/tmp"
export MPLCONFIGDIR="$TMPDIR/mpl"
mkdir -p "$MPLCONFIGDIR"
echo "NEW_OUTPUT $J"
cpu10 sources
cpu10 scan --jobs 4
cpu10 curation
cpu10 pool
cpu10 data --freeze
cpu10 data
cpu10 axes --freeze
cpu10 axes
cpu10 bank --freeze
hy10 bank
for s in "${seeds[@]}";do
    free6
    gpu10 pilot --seed "$s" --adjust --stages r8 --tag dev
done
cpu10 dev real r8 r9
for phase in window core;do
  for s in 20261213 20261214;do
    free6
    hy10 learn "$phase" --seed "$s"
  done
  for s in 20261213 20261214;do
    free6
    hy10 learn "$phase" --seed "$s" --run
  done
done
cpu10 exposure
for s in 20261213 20261214;do
  free6
  gpu10 candidate --seed "$s" --stages w1760 c120 c360 c720
done
for m in safe_w1760 safe_c120 safe_c360 safe_c720; do
    cpu10 dev "$m"
    cpu10 dev_contact "mesh_$m" --stage "$m" --sweep
done
cpu10 selection
"$V2P" -B -c 'import json,os,sys; sys.exit(not json.load(open(os.environ["J"]+"/selection.json"))["screening"])'
test ! -e "$J/locked.sha256"
sha256sum round10/{__init__,entry,sources,scan,curation,bouts,pool,data,bank,axes,field,context,windows,train,adapt,refine,learn,pilot,adapt_dev,candidate,dev,dev_contact,metrics,selection,binding,single,worker,bridge,surface,clearance}.py "$J"/{bank,selection,donors/manifest,wrists/manifest}.json "$J"/{window,core}/*/verified.json > "$J/locked.sha256"
sha256sum --quiet -c "$J/locked.sha256" "$U/paired.sha256" "$U/episode.sha256" "$U/frozen.sha256" "$N/locked.sha256"
for key in 20261213 20261214; do
    "$V2P" -Bu -m round10.bridge "r10_$key" --dry
    free6
    gpu10 single "$key" >"$J/bypass_$key.log" 2>&1
    tail -1 "$J/bypass_$key.log"
done
call10() {
    local variant="$1" testname="$2"
    local log="$J/${testname}_$variant.log"
    test ! -e "$log"
    sha256sum --quiet -c "$J/locked.sha256"
    free6
    date -Is
    echo START "$variant" "$testname"
    "$V2P" -Bu -m round10.bridge "$variant" --trial "$testname" >"$log" 2>&1
    tail -1 "$log" |cut -c1-90
}
for key in 20261213 20261214; do
    call10 "r9_$key" fresh
    call10 "r10_$key" http
    free6
    gpu10 surface "r10_$key" >"$J/surface_$key.log" 2>&1
    tail -1 "$J/surface_$key.log"
done
for key in 20261214 20261213; do
    call10 "r10_$key" restart
    call10 "r9_$key" restart
done
cpu10 timing
cpu10 integrity --training
roles=()
for r in 6 8 9;do for s in 20261213 20261214;do roles+=("r${r}_$s");done;done
cpu10 measures "${roles[@]}"
cpu10 contacts "${roles[@]}"
cpu10 breakdown "${roles[@]}"
cpu10 audit "${roles[@]}"
for key in 20261213 20261214;do
    cpu10 measures "r10_$key"
    cpu10 audit "r10_$key"
    cpu10 breakdown "r10_$key"
    cpu10 contacts "r10_$key"
done
cpu10 measures
cpu10 audit
cpu10 integrity --exports
cpu10 onset
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
"$VP" -Bu -m round10.review --jobs 2
cpu10 zoom --jobs 2
cpu10 package
for f in "$J"/review/videos/*.mp4;do
    ffmpeg -nostdin -v error -xerror -threads 1 -i "$f" -map 0:v:0 -f null -
    echo "DECODABLE $(basename "$f")"
done
cpu10 report
if [[ "${ROUND10_PROBE:-0}" == 1 ]];then
    (
        export CUDA_VISIBLE_DEVICES=1
        for s in "${seeds[@]}";do
            free6
            hy10 probe --seed "$s"
        done
    )
    cpu10 probe_report
fi
cpu10 integrity --seal
cpu10 integrity
date -Is
echo "ROUND10_OK new $J"
