#!/usr/bin/env bash
# Private server harness. Explicit 'new' only. Never replace the release or a previous run.
set -euo pipefail
umask 077
mode=${1:-check}
case "$mode" in check|verify|new) ;; *) echo "usage: bash round8/replay.sh [check|verify|new]" >&2; exit 2 ;; esac
source /home/cxm2/data/motion-gen/outputs/round8_issue10_20261213/env.sh
cd "$M"
test "$(realpath "${BASH_SOURCE[0]}")" = "$M/round8/replay.sh"
test "$CUDA_VISIBLE_DEVICES" = 1
sha256sum --quiet -c "$T/training.sha256" "$Z/recipe.sha256" "$R/locked_source.sha256"
test "$(sha256sum "$T/http/comparison.json" | cut -d' ' -f1)" = 1779b1a978c0c191038ad6e26020d662a89c5f3568babcd9b0141d34c35f4359
seeds=(20261213 20261214)

if [[ "$mode" != new ]]; then
    sha256sum --quiet -c "$U/teacher.sha256" "$U/motion.sha256" "$U/episode.sha256" "$U/sustain.sha256" "$U/frozen.sha256"
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$V2P" -B -m unittest discover -s tests -p 'test*.py'
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 "$V2P" -BO -m unittest discover -s tests -p 'test_round*.py'
    for s in "${seeds[@]}"; do
        "$V2P" -Bu -m round8.loopback "r8_$s" --dry
    done
    if [[ "$mode" == verify ]]; then
        sha256sum --quiet -c "$U/paired.sha256" "$U/release.sha256"
        cpu8 performance
        cpu8 verify --trial http --folder original_review --name Original_Offline
        cpu8 verify --trial centered
        cpu8 integrity
    fi
    exit 0
fi

free6
test "$(df --output=avail -B1 "$U" | tail -n1)" -gt 10737418240
U=$(mktemp -d "$O/round8_recheck.XXXXXXXX")
export U TMPDIR="$U/tmp" MPLCONFIGDIR="$U/tmp/mpl"
mkdir -p "$MPLCONFIGDIR"
printf 'New isolated output: %s\n' "$U"
cpu8 census
gpu8 data
cpu8 quality
cpu8 bank
sha256sum round8/{bank,data,quality,learn,probe,motion,episode,sustain}.py \
  "$U"/{delta/manifest,agreement,calibration}.json > "$U/training.sha256"
for stage in learn motion episode sustain; do
    for op in dry run; do
        args=()
        if [[ "$op" == run ]]; then args+=(--run); fi
        for s in "${seeds[@]}"; do
            sha256sum --quiet -c "$U/training.sha256" "$T/training.sha256"
            free6
            if [[ "$stage" == learn ]]; then
                gpu8 learn --seed "$s" "${args[@]}"
            else
                (cd "$HYROOT" && PYTHONPATH="$M" "$HY" -Bu -m "round8.$stage" --seed "$s" "${args[@]}")
            fi
        done
    done
    if [[ "$stage" == learn ]]; then cpu8 probe; else cpu8 "$stage" --probe; fi
done
cpu8 exposure
cpu8 crop_audit
cpu8 window_prior
for stage in sustain episode; do
    for s in "${seeds[@]}"; do
        free6
        gpu8 pilot "$s" "$stage" --tag choose
    done
done
cpu8 decide

# R8 uses the pre-selected episode checkpoint for both seeds.
sha256sum round8/*.py round8/review.html round8/handview.html "$U"/{calibrated,motion,episode,sustain}/*/verified.json \
  "$U"/pilot_summary.json > "$U/frozen.sha256"
for s in "${seeds[@]}"; do
    "$V2P" -Bu -m round8.loopback "r8_$s" --dry
done
for s in "${seeds[@]}"; do
    sha256sum --quiet -c "$U/frozen.sha256"
    free6
    gpu8 sample --seed "$s"
    cpu8 evaluate --seed "$s"
done
for s in "${seeds[@]}"; do
    sha256sum --quiet -c "$U/frozen.sha256"
    free6
    "$V2P" -Bu -m round8.loopback "r8_$s" --trial http
    free6
    gpu8 surface "r8_$s"
done
cpu8 compare
cpu8 audit
cpu8 limits
for s in "${seeds[@]}"; do cpu8 rig_diagnostic http "$s"; done
cpu8 diagnostics http
cpu8 residuals http --raw
cpu8 residuals http

render_pair() {
    local trial=$1 folder=$2 name=$3
    ( export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
      "$VP" -Bu -m round8.review --workers 3 --trial "$trial" --folder "$folder"
      "$VP" -Bu -m round8.projections --workers 3 --folder "$folder"
    )
    cpu8 package --trial "$trial" --folder "$folder" --name "$name"
    cpu8 verify --trial "$trial" --folder "$folder" --name "$name"
    for p in "$U/$folder/videos/"*.mp4; do
        ffmpeg -nostdin -xerror -v error -threads 2 -i "$p" -map 0:v:0 -f null -
    done
}
render_pair http original_review Original_Offline

# The paired prior is an extra experiment, downstream of the original evidence.
cpu8 noise_probe > "$U/noise_probe.log"
cpu8 receptive
cpu8 variance
cpu8 crossed lock
free6
"$V2P" -Bu -m round8.center_service r8_20261213 --trial perf_fusion --timing-only --fuse
cpu8 performance
sha256sum --quiet -c "$U/frozen.sha256" "$T/training.sha256"
sha256sum round8/center*.py round8/noise_probe.py "$U/noise_probe.log" "$U/local_priors.json" > "$U/paired.sha256"
for s in "${seeds[@]}";do
    sha256sum --quiet -c "$U/paired.sha256"
    free6
    (cd "$HYROOT" && "$HY" -Bu "$M/round8/center_entry.py" pilot "$s" prior_dev) > "$U/dev_$s.log" 2>&1
    echo PROBE_COMPLETE "$s"
done
cpu8 center_dev
sha256sum --quiet -c "$U/frozen.sha256" "$U/paired.sha256" "$T/training.sha256"
for s in "${seeds[@]}"; do
    "$V2P" -Bu -m round8.center_service "r8_$s" --dry
done
for s in "${seeds[@]}";do
    sha256sum --quiet -c "$U/frozen.sha256" "$U/paired.sha256"
    free6
    (cd "$HYROOT" && "$HY" -Bu "$M/round8/center_entry.py" sample "$s" centered) > "$U/center_raw_$s.log" 2>&1
    echo RAW_DONE "$s"
    cpu8 evaluate --seed "$s" --trial centered > "$U/center_ev_$s.log" 2>&1
    echo EVAL_DONE "$s"
done
echo START_LOOPBACK
date -Is
for s in "${seeds[@]}";do
    sha256sum --quiet -c "$U/frozen.sha256" "$U/paired.sha256"
    free6
    "$V2P" -Bu -m round8.center_service "r8_$s" --trial centered --fuse > "$U/center_http_$s.log" 2>&1
    echo SERVICE_DONE "$s"
    free6
    gpu8 surface "r8_$s" --trial centered > "$U/center_surface_$s.log" 2>&1
    echo MESH_DONE "$s"
    cpu8 rig_diagnostic centered "$s"
done
cpu8 compare --trial centered > "$U/center_compare.log" 2>&1
cpu8 audit --trial centered > "$U/center_audit.log" 2>&1
cpu8 limits --trial centered > "$U/center_limits.log" 2>&1
cpu8 diagnostics centered > "$U/center_diagnostics.log" 2>&1
cpu8 contrast > "$U/contrast.log" 2>&1
cpu8 gaps
cpu8 crossings
cpu8 residuals centered --raw
cpu8 residuals centered

# Additional coverage, all four commands on each independent source.
sha256sum --quiet -c "$U/frozen.sha256" "$U/paired.sha256"
cpu8 crossed lock
for role in r6_20261213 r6_20261214 r7_20261213 r7_20261214 r8_20261213 r8_20261214; do
    sha256sum --quiet -c "$U/frozen.sha256" "$U/paired.sha256" "$T/training.sha256"
    free6
    "$V2P" -Bu -m round8.crossed run --trial centered --role "$role"
    echo SIDE_COMPLETED "$role"
done
cpu8 crossed summary --trial centered
for role in r8_20261213 r8_20261214; do
    free6
    "$V2P" -Bu -m round8.crossed run --trial http --role "$role"
    echo BASE_SIDE_COMPLETED "$role"
done
cpu8 side_pairs

# Fixed prompts, fresh random draws. This keeps inference seeds as the pairing unit.
sha256sum --quiet -c "$U/frozen.sha256" "$U/paired.sha256"
cpu8 stability lock
for role in r6_20261213 r6_20261214 r7_20261213 r7_20261214 r8_20261213 r8_20261214; do
    sha256sum --quiet -c "$U/frozen.sha256" "$U/paired.sha256" "$T/training.sha256"
    free6
    "$V2P" -Bu -m round8.stability run --trial centered --role "$role"
    echo NOISE_COMPLETED "$role"
done
for role in r8_20261213 r8_20261214; do
    free6
    "$V2P" -Bu -m round8.stability run --trial http --role "$role"
    echo BASE_NOISE_COMPLETED "$role"
done
cpu8 stability summary
cpu8 wave_audit

# Fresh order-controlled second timing, no additional training.
for role in r7_20261213 r8_20261213 r8_20261214 r7_20261214; do
    sha256sum --quiet -c "$U/frozen.sha256" "$U/paired.sha256" "$T/training.sha256"
    free6
    "$V2P" -Bu -m round8.timing "$role"
done
cpu8 timing summary
# Cross-process numerical drift. Keep separate from both timed comparisons.
for role in r8_20261213 r8_20261214; do
    "$V2P" -Bu -m round8.restart "$role" --dry
done
for role in r8_20261213 r8_20261214; do
    sha256sum --quiet -c "$U/frozen.sha256" "$U/paired.sha256" "$T/training.sha256"
    free6
    "$V2P" -Bu -m round8.restart "$role"
done
cpu8 restart summary
render_pair centered review Round8_Offline
OPENBLAS_NUM_THREADS=1 cpu8 handview render
cpu8 handview package
cpu8 integrity --record
