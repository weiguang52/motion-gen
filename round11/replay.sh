#!/usr/bin/env bash
# Launch only in the private research checkout. No model or production service writes.
set -euo pipefail
umask 077
: "${K11:?source the private Round 11 env.sh or set K11 first}"
parent=$(realpath "$K11")
cd "$(dirname "$0")/.."
work=$(pwd -P)
test -f "$parent/env.sh"
source "$parent/env.sh"
test "$(realpath "$M")" = "$work"
test "$parent" = "$(realpath "$K11")"
test "$parent" = "$O/$(basename "$parent")"
[[ "$(basename "$parent")" == round11_* ]]
test "$CUDA_VISIBLE_DEVICES" = 1
cd "$M"
seeds=(20261213 20261214)
models=()
for v in 6 8 9 10 11; do for seed in "${seeds[@]}";do models+=("r${v}_${seed}");done;done
video11() {
    CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        "$VP" -Bu -m "round11.$1" "${@:2}"
}
quick11() {
    sha256sum --quiet -c "$J/locked.sha256" "$J/release.sha256" "$K11/locked.sha256"
    if test -e "$K11/release.sha256"; then
        sha256sum --quiet -c "$K11/release.sha256"
    fi
    cpu11 challenge
    cpu11 binding
}
verify11() {
    quick11
    cpu11 coverage --verify
    cpu11 diagnosis --verify
    cpu11 dev --verify r10 b18 a08 a16 b12 v18 v20
    cpu11 measures --verify "${models[@]}"
    cpu11 measures --verify
    for seed in "${seeds[@]}";do cpu11 dynamics "$seed" --verify;done
    cpu11 blind --verify
    video11 package --verify --decode
    video11 package --blind --verify --decode
    cpu11 report --verify
    echo VERIFIED
}
seal11() {
    # Immutable numeric and media inputs. QA slots, scratch caches and subsequent
    # human answers are deliberately outside this machine-evidence snapshot.
    quick11
    test -f "$K11/reports.json"
    test ! -e "$K11/release.sha256"
    (
        set -C
        {
            sha256sum round11/*.py round11/*.html round11/*.sh tests/test_round11.py
            sha256sum "$K11"/*.json "$K11"/locked.sha256 "$K11"/Round11_*.{md,html}
            find "$K11"/{trials,probe,bypass,fresh,http,restart,blind8,measures,contact,private,review,blind} \
                -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.npz' -o -name '*.mp4' -o -name '*.bin' \) \
                -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum
        } > "$K11/release.sha256"
    )
    sha256sum --quiet -c "$K11/release.sha256"
    echo RELEASE
    sha256sum "$K11/release.sha256"
}
new11() {
    # Use its own private staging directory and a fresh, independent blinding key.
    local name="$1"
    [[ "$name" =~ ^round11_replay_[A-Za-z0-9_]+$ ]]
    test ! -e "$O/$name"
    test ! -L "$O/$name"
    quick11
    mkdir -m 700 -- "$O/$name"
    export K11="$O/$name"
    export TMPDIR="$K11/tmp" MPLCONFIGDIR="$K11/tmp/mpl"
    mkdir -m 700 -- "$TMPDIR" "$MPLCONFIGDIR"
    {
        printf 'source %q\n' "$parent/env.sh"
        printf 'export K11=%q TMPDIR=%q MPLCONFIGDIR=%q\n' "$K11" "$TMPDIR" "$MPLCONFIGDIR"
    } > "$K11/env.sh"
    cpu11 challenge --freeze
    cpu11 blind --allocate
    cpu11 coverage
    for seed in "${seeds[@]}"; do
        free6
        gpu11 probe --seed "$seed"
        free6
        gpu11 capacity --seed "$seed"
        free6
        gpu11 pilot --seed "$seed"
    done
    cpu11 diagnosis
    cpu11 dev r10 b18 a08 a16 b12 v18 v20
    source round11/service.sh lock
    # A different selected model needs its own evaluation protocol and labels.
    "$V2P" -B -c 'import json,sys
if json.load(open(sys.argv[1]))["stage"] != "b18": raise SystemExit("different development choice")' "$K11/selection.json"
    source round11/service.sh bypass
    source round11/service.sh service
    cpu11 measures "${models[@]}"
    cpu11 measures
    for seed in "${seeds[@]}"; do
        cpu11 contacts "r11_$seed"
        cpu11 dynamics "$seed"
    done
    video11 films --jobs 2
    video11 films --blind --jobs 2
    video11 package
    video11 package --blind
    cpu11 report
    seal11
    verify11
}
case "${1:-check}" in
    check) quick11 ;;
    seal) seal11 ;;
    verify) verify11 ;;
    new) new11 "${2:?supply a new round11_replay_<name> directory name}" ;;
    *) echo 'usage: bash round11/replay.sh [check|seal|verify|new round11_replay_<name>]' >&2; exit 2 ;;
esac
