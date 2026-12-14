#!/usr/bin/env bash
# Research workspace only. Run from the same archived installation on GPU 1.
set -euo pipefail
umask 077
: "${K13:?source the private Round 13 env.sh first}"
here=$(realpath "$K13")
cd "$(dirname "$0")/.."
top=$(pwd -P)
source "$here/env.sh"
test "$(realpath "$M")" = "$top"
test "$here" = "$(realpath "$K13")"
test "$here" = "$O/$(basename "$here")"
[[ "$(basename "$here")" =~ ^round13_[A-Za-z0-9_]+$ ]]
test "$CUDA_VISIBLE_DEVICES" = 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$M"
seeds=(20261213 20261214)
cpu() { CUDA_VISIBLE_DEVICES='' "$V2P" -Bu -m "round13.$1" "${@:2}"; }
media() { CUDA_VISIBLE_DEVICES='' "$VP" -Bu -m "round13.$1" "${@:2}"; }
backend() { free6; (cd "$HYROOT"; "$HY" -Bu "$M/round13/entry.py" "$@"); }
loopback() { free6; "$V2P" -Bu -m "round13.$1" "${@:2}"; }
check13() {
    git diff --quiet 609550fedf29945d267f2bfbb80e03bbd369e417 -- round{1..12} serve
    echo "9495a54081f77892cdbfbc4d2d6a0a23056f72385e5831696897fc0224f80699  $K12/release.sha256" | sha256sum -c --quiet -
    sha256sum -c --quiet "$K12/release.sha256"
    if test -f "$K13/frozen.sha256"; then sha256sum -c --quiet "$K13/frozen.sha256"; fi
    for s in "${seeds[@]}"; do "$V2P" -Bu -m round13.capture "r13_$s" check; done
    CUDA_VISIBLE_DEVICES='' "$V2P" -Bu -m unittest discover -s tests -p 'test_round13*.py'
    echo CHECK_OK
}
ratings() {
    for arm in r6 r11 probe r13; do cpu stance "$arm" "$@"; done
    for seed in "${seeds[@]}"; do
        role="r13_$seed"
        cpu audit "$role" "$@"
        media tracks "$role" "$@"
        backend surface "$role" http "$@"
        cpu floor "$role" "$@"
        # --replay already writes the fixed-history scores. Always compare here.
        cpu repeat "$role" --verify
        backend surface "$role" restart "$@"
        backend floor_mesh "$role" "$@"
        backend components "$role" --batch 2 "$@"
    done
    cpu audit restart "$@"
    cpu stability "$@"
    media ledger "$@"
}
packages() {
    media package "$@"
    media quick "$@"
    media report "$@"
    media links
}
seal13() {
    check13
    media videos --verify
    packages --verify
    test ! -e "$K13/release.sha256"
    (
        set -C
        {
            sha256sum round13/*.py round13/*.html round13/*.sh tests/test_round13*.py
            sha256sum "$K13"/{frozen.sha256,*.json,*.npz,cases.csv,Round13_*.md,Round13_*.html}
            find "$K13"/{http,restart,repeat,tracks,videos,bypass,ablation,probe} -type f \
               \( -name '*.json' -o -name '*.jsonl' -o -name '*.npz' -o -name '*.npy' \
                  -o -name '*.mp4' -o -name '*.bin' \) -print0 |
               LC_ALL=C sort -z | xargs -0 -r sha256sum
        } > "$K13/release.sha256"
    )
    sha256sum -c --quiet "$K13/release.sha256"
    sha256sum "$K13/release.sha256"
    echo SEALED
}
verify13() {
    check13
    sha256sum -c --quiet "$K13/release.sha256"
    ratings --verify
    media videos --verify --decode
    packages --verify
    echo ROUND13_VERIFIED
}
new13() {
    local name="$1"
    [[ "$name" =~ ^round13_replay_[A-Za-z0-9_]+$ ]]
    test ! -e "$O/$name" && test ! -L "$O/$name" || return 1
    check13
    free6
    mkdir -m 700 -- "$O/$name"
    export K13="$O/$name"
    export TMPDIR="$K13/tmp" MPLCONFIGDIR="$K13/tmp/mpl"
    mkdir -m 700 -- "$TMPDIR" "$MPLCONFIGDIR"
    {
        printf 'source %q\n' "$K12/env.sh"
        printf 'export K13=%q TMPDIR=%q MPLCONFIGDIR=%q\n' "$K13" "$TMPDIR" "$MPLCONFIGDIR"
    } > "$K13/env.sh"
    sha256sum round13/{__init__,route,field,body,balance,transfer,paths,entry,worker,single,capture,client}.py \
        "$K12"/{release.sha256,plan.json,histories.npz,histories.json} \
        "$K11"/{selection,challenge}.json > "$K13/frozen.sha256"
    for s in "${seeds[@]}"; do loopback probe "$s"; done
    for s in "${seeds[@]}"; do backend single "$s"; done
    for phase in http restart trace; do
        for s in "${seeds[@]}"; do
            sha256sum -c --quiet "$K13/frozen.sha256"
            loopback capture "r13_$s" "$phase"
        done
    done
    for s in "${seeds[@]}"; do loopback repeat "r13_$s" --replay; done
    ratings
    media movies --jobs 2
    media videos --decode
    packages
    seal13
    verify13
}
case "${1:-check}" in
  check) check13 ;;
  audit) check13; ratings --verify ;;
  seal) seal13 ;;
  verify) verify13 ;;
  new) new13 "${2:?supply a fresh round13_replay_NAME}" ;;
  *) echo 'usage: bash round13/replay.sh check|audit|seal|verify|new round13_replay_NAME' >&2; exit 2 ;;
esac
