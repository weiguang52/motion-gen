#!/usr/bin/env bash
# Use the private server's read-only R5-R8 dependencies; do not target the deployed server.
set -euo pipefail
umask 077
mode=${1:-check}
case "$mode" in check|verify|new) ;; *) echo "usage: bash round9/replay.sh [check|verify|new]" >&2; exit 2 ;; esac
source /home/cxm2/data/motion-gen/outputs/round9_issue10_20261213/env.sh
cd "$M"
test "$(realpath "${BASH_SOURCE[0]}")" = "$M/round9/replay.sh"
for tool in ffmpeg ffprobe;do command -v "$tool" >/dev/null;done
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 "$VP" -B - <<'PY'
from round9.video import backdrop
from round1.codec import check
img=backdrop(dict(key="01_test",line="R9",group="check"),[(0.,120.),(0.,120.)])
check(img.shape==(880,1440,3),"incomplete rendering environment")
print("RENDERER_OK")
PY
test "$CUDA_VISIBLE_DEVICES" = 1
sha256sum --quiet -c "$T/training.sha256" "$Z/recipe.sha256" "$R/locked_source.sha256"
sha256sum --quiet -c "$U/episode.sha256" "$U/paired.sha256" "$U/frozen.sha256" "$U/release.sha256"
seeds=(20261213 20261214)
if [[ "$mode" != new ]]; then
    sha256sum --quiet -c "$N/locked.sha256"
    CPU_LIMIT=2
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=$CPU_LIMIT OPENBLAS_NUM_THREADS=1 "$V2P" -Bu -m unittest discover -s tests -p 'test*.py'
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=$CPU_LIMIT OPENBLAS_NUM_THREADS=1 "$V2P" -BO -m unittest discover -s tests -p 'test_round*.py'
    cpu9 data verify
    for s in "${seeds[@]}"; do
        "$V2P" -Bu -m round9.bridge "r9_$s" --dry
    done
    if [[ "$mode" == verify ]]; then
        sha256sum --quiet -c "$N/release.sha256"
        cpu9 integrity
    fi
    exit 0
fi

# Explicit new research reproduction only. Baseline and published paths stay immutable.
free6
test "$(df --output=avail -B1 "$N" | tail -n1)" -gt 10737418240
N=$(mktemp -d "$O/round9_recheck.XXXXXXXX")
export N TMPDIR="$N/tmp" MPLCONFIGDIR="$N/tmp/mpl"
mkdir -p "$MPLCONFIGDIR"
exec > >(tee -a "$N/replay.log") 2>&1
echo "New isolated output $N"
date -Is
cpu9 data freeze
cpu9 data verify
cpu9 windows
cpu9 crop_audit
for stage in train guard;do
    for phase in dry run;do
        args=()
        if [[ "$phase" == run ]];then args+=(--run);fi
        for s in "${seeds[@]}";do
            free6
            if [[ "$stage" == guard ]];then
                hy9 guard --seed "$s" "${args[@]}"
            else
                gpu9 train --seed "$s" "${args[@]}"
            fi
        done
    done
    for s in "${seeds[@]}";do
        free6
        if [[ "$stage" == guard ]];then
            gpu9 pilot --seed "$s" --stages guard
        else
            gpu9 pilot --seed "$s"
        fi
    done
done

cpu9 resolve
for s in "${seeds[@]}";do
    free6
    gpu9 pilot --seed "$s" --stages guard mid s800 --tag joint --adjust
done
for stage in guard mid s800;do
    cpu9 dev_contact "full_$stage" --stage "$stage" --folder joint --raw --sweep
done
cpu9 selection
sha256sum round9/{__init__,entry,windows,data,cycles,train,guard,pilot,shape,resolve,single,worker,binding,selection,bridge,surface}.py "$N"/{selection,windows,short/manifest}.json "$N"/{train,guard,mid}/*/verified.json > "$N/locked.sha256"
sha256sum --quiet -c "$N/locked.sha256" "$U/paired.sha256" "$U/episode.sha256" "$U/frozen.sha256"
for key in 20261213 20261214; do
    "$V2P" -Bu -m round9.bridge "r9_$key" --dry
    free6
    gpu9 single "$key" >"$N/bypass_$key.log" 2>&1
    tail -1 "$N/bypass_$key.log"
done
old=(r6_20261213 r6_20261214 r8_20261213 r8_20261214)
cpu9 measures "${old[@]}"
cpu9 contacts "${old[@]}"
cpu9 breakdown "${old[@]}"
call9() {
  local variant="$1" testname="$2"
  local log="$N/${testname}_$variant.log"
  test ! -e "$log"
  sha256sum --quiet -c "$N/locked.sha256"
  free6
  date -Is
  echo STARTING "$variant" "$testname"
  "$V2P" -Bu -m round9.bridge "$variant" --trial "$testname" >"$log" 2>&1
  tail -1 "$log"
}
for key in 20261213 20261214; do
    call9 "r8_$key" fresh
    call9 "r9_$key" http
    free6
    gpu9 surface "r9_$key" > "$N/surface_$key.log" 2>&1
    tail -1 "$N/surface_$key.log"
done
for key in 20261214 20261213; do
    call9 "r9_$key" restart
    call9 "r8_$key" restart
done
for s in "${seeds[@]}";do
    cpu9 measures "r9_$s"
    cpu9 contacts "r9_$s"
    cpu9 breakdown "r9_$s"
    free6
    hy9 attribution "$s"
done
cpu9 measures
cpu9 timing
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
"$VP" -Bu -m round9.review --jobs 2
cpu9 zoom --jobs 2
cpu9 package
for f in "$N"/review/videos/*.mp4;do
   ffmpeg -nostdin -v error -xerror -threads 1 -i "$f" -map 0:v:0 -f null -
   echo "DECODABLE $(basename "$f")"
done
cpu9 report
cpu9 integrity --seal
cpu9 integrity
date -Is
