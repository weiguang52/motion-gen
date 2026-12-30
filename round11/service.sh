#!/usr/bin/env bash
# Private experiment; call via replay.sh or after sourcing this experiment's env.sh.
set -euo pipefail
umask 077
type cpu11 >/dev/null
test "$CUDA_VISIBLE_DEVICES" = 1
test "$(realpath "$K11")" = "$O/$(basename "$K11")"
[[ "$(basename "$K11")" == round11_* ]]
cd "$M"
sha256sum --quiet -c "$J/locked.sha256" "$J/release.sha256"
seeds=(20261213 20261214)
locked() {
    sha256sum --quiet -c "$K11/locked.sha256"
}
serve_trial() {
    local role="$1" phase="$2"
    local log="$K11/${phase}_$role.log"
    test ! -e "$log"
    locked
    free6
    date -Is
    echo "BEGIN $role $phase"
    "$V2P" -Bu -m round11.bridge "$role" --trial "$phase" >"$log" 2>&1
    tail -1 "$log" | cut -c1-93
}
case "${1:-}" in
    lock)
        test ! -e "$K11/locked.sha256"
        cpu11 challenge
        cpu11 binding
        sha256sum round11/{__init__,entry,binding,bridge,single,worker,early,packing,paths,release,pilot,probe,dev,coverage,capacity,diagnosis,blind,inventory,challenge,onset,surface,timing,measures,contacts}.py \
            "$K11"/{selection,challenge,isolation,coverage,capacity_*,trial_*}.json "$K11/private/sides.json" \
            "$J"/selection.json "$J"/core/*/c720.npz "$U"/{episode,paired,frozen}.sha256 "$N"/locked.sha256 > "$K11/locked.sha256"
        locked
        for s in "${seeds[@]}"; do
            "$V2P" -Bu -m round11.bridge "r11_$s" --dry
            "$V2P" -Bu -m round11.bridge "r10_$s" --trial fresh --dry
            "$V2P" -Bu -m round11.bridge "r8_$s" --trial blind8 --dry
        done
        ;;
    bypass)
        locked
        for s in "${seeds[@]}"; do
            free6
            test ! -e "$K11/bypass_$s.log"
            gpu11 single "$s" > "$K11/bypass_$s.log" 2>&1
            tail -1 "$K11/bypass_$s.log"
        done
        ;;
    service)
        for s in "${seeds[@]}"; do
            serve_trial "r10_$s" fresh
            serve_trial "r11_$s" http
            free6
            gpu11 surface "r11_$s" > "$K11/surface_$s.log" 2>&1
            tail -1 "$K11/surface_$s.log"
        done
        for s in 20261214 20261213; do
            serve_trial "r11_$s" restart
            serve_trial "r10_$s" restart
        done
        cpu11 timing
        for s in "${seeds[@]}"; do serve_trial "r8_$s" blind8; done
        cpu11 blind
        locked
        ;;
    *) echo "choose lock | bypass | service" >&2; exit 2 ;;
esac
