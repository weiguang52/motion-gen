#!/usr/bin/env bash
# Run inside the isolated research checkout with K12/env.sh already sourced.
set -euo pipefail
umask 077
: "${K12:?source the private Round 12 env.sh first}"
: "${K11:?missing Round 11 environment}"
test "$(realpath "$K12")" = "$O/$(basename "$K12")"
[[ "$(basename "$K12")" =~ ^round12_[a-zA-Z0-9_]+$ ]]
test "$(pwd -P)" = "$(realpath "$M")"
test "$CUDA_VISIBLE_DEVICES" = 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
p12() { "$V2P" -Bu -m "round12.$1" "${@:2}"; }
roles=(r11_20261213 r6_20261213 r6_20261214 r11_20261214)
lock12() { sha256sum --quiet -c "$K12/frozen.sha256" "$K11/locked.sha256"; }
call12() {
    local role="$1" trial="$2" opts=()
    local log="$K12/${trial}_${role}.log"
    if test "$trial" = restart; then opts+=(--restart); fi
    test ! -e "$log"
    lock12
    free6
    date -Is
    echo "BEGIN $role $trial"
    p12 capture "$role" "${opts[@]}" >"$log" 2>&1
    grep '^HTTP_COMPLETE' "$log"
}
case "${1:-check}" in
    sources)
        p12 histories
        p12 plan
        ;;
    freeze)
        test ! -e "$K12/frozen.sha256"
        p12 histories --verify
        p12 plan --verify
        for role in "${roles[@]}"; do p12 capture "$role" --dry; done
        sha256sum round12/{__init__,paths,plan,capture,metrics,histories}.py round12/collect.sh \
             "$K12"/{plan.json,histories.json,histories.npz} \
             "$K11"/{locked.sha256,selection.json,challenge.json} >"$K12/frozen.sha256"
        lock12
        ;;
    check) lock12 ;;
    run)
        for role in "${roles[@]}"; do call12 "$role" http; done
        for role in r11_20261214 r11_20261213; do call12 "$role" restart; done
        lock12
        ;;
    *) echo "choose sources, freeze, check or run" >&2; exit 2 ;;
esac
