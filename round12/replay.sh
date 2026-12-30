#!/usr/bin/env bash
# Private analysis workspace. Commands never overwrite earlier runs or start a production server.
set -euo pipefail
umask 077
: "${K12:?source the private Round 12 env.sh first}"
parent=$(realpath "$K12")
cd "$(dirname "$0")/.."
work=$(pwd -P)
source "$parent/env.sh"
test "$(realpath "$M")" = "$work"
test "$(realpath "$K12")" = "$parent"
test "$parent" = "$O/$(basename "$parent")"
[[ "$(basename "$parent")" =~ ^round12_[A-Za-z0-9_]+$ ]]
test "$CUDA_VISIBLE_DEVICES" = 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export -f free6
cd "$M"
roles=(r11_20261213 r6_20261213 r6_20261214 r11_20261214)
seeds=(20261213 20261214)
cpu12() { CUDA_VISIBLE_DEVICES='' "$V2P" -Bu -m "round12.$1" "${@:2}"; }
media12() { CUDA_VISIBLE_DEVICES='' "$VP" -Bu -m "round12.$1" "${@:2}"; }
mesh12() {
    free6
    (cd "$HYROOT"; PYTHONPATH="$M" "$HY" -Bu -m "round12.$1" "${@:2}")
}
quick12() {
    bash round12/collect.sh check
    if test -e "$K12/release.sha256"; then sha256sum --quiet -c "$K12/release.sha256"; fi
    echo "CHECK_OK $K12"
}
ratings12() {
    for role in "${roles[@]}"; do
        cpu12 audit "$role" "$@"
        media12 tracks "$role" "$@"
        mesh12 surface "$role" "$@"
    done
    cpu12 audit restart "$@"
    for seed in "${seeds[@]}"; do
        if test "$#" = 0; then free6; "$V2P" -Bu -m round12.intervene "$seed"; fi
        mesh12 explain "$seed" "$@"
    done
    media12 ledger "$@"
    cpu12 breakdown "$@"
    media12 package "$@"
    media12 routing "$@"
    media12 report "$@"
}
audit12() {
    quick12
    cpu12 histories --verify
    cpu12 plan --verify
    ratings12 --verify
    echo RATINGS_VERIFIED
}
verify12() {
    audit12
    media12 videos --verify --decode
    quick12
    echo VERIFIED
}
seal12() {
    quick12
    test ! -e "$K12/release.sha256"
    test -s "$K12/videos.json"
    test -s "$K12/reports.json"
    media12 videos --verify
    media12 report --verify
    (
        set -C
        {
            sha256sum round12/*.py round12/*.html round12/*.sh tests/test_round12.py
            sha256sum "$K12"/frozen.sha256 "$K12"/*.json "$K12"/*.npz "$K12"/cases.csv \
                      "$K12"/Round12_*.{md,html}
            find "$K12"/{http,restart,tracks,videos,intervention} -type f \
                 \( -name '*.json' -o -name '*.jsonl' -o -name '*.npz' -o -name '*.npy' \
                    -o -name '*.mp4' -o -name '*.bin' \) -print0 |
                LC_ALL=C sort -z | xargs -0 -r sha256sum
        } > "$K12/release.sha256"
    )
    quick12
    sha256sum "$K12/release.sha256"
    echo SEALED
}
new12() {
    local name="$1"
    [[ "$name" =~ ^round12_replay_[A-Za-z0-9_]+$ ]]
    test ! -e "$O/$name"
    test ! -L "$O/$name"
    quick12
    free6
    mkdir -m 700 -- "$O/$name"
    export K12="$O/$name"
    export TMPDIR="$K12/tmp" MPLCONFIGDIR="$K12/tmp/mpl"
    mkdir -m 700 -- "$TMPDIR" "$MPLCONFIGDIR"
    {
        printf 'source %q\n' "$K11/env.sh"
        printf 'export K12=%q TMPDIR=%q MPLCONFIGDIR=%q\n' "$K12" "$TMPDIR" "$MPLCONFIGDIR"
    } > "$K12/env.sh"
    bash round12/collect.sh sources
    bash round12/collect.sh freeze
    bash round12/collect.sh run
    ratings12
    media12 movies --jobs 2
    media12 videos --decode
    seal12
    verify12
}
case "${1:-check}" in
    check) quick12 ;;
    audit) audit12 ;;
    verify) verify12 ;;
    seal) seal12 ;;
    new) new12 "${2:?use an unused round12_replay_<name> directory}" ;;
    *) echo "usage: bash round12/replay.sh [check|audit|verify|seal|new round12_replay_<name>]" >&2; exit 2 ;;
esac
