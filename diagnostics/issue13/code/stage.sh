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
    run=$(bash "${T2M_ROOT:-$HOME/data/T2M}/experiments/run.sh" motion-gen 13 waveform)
    mkdir -p "$run"/{raw,logs,tmp/mpl,hy/ckpts}
    for f in "$HYROOT"/*; do
      [[ "${f##*/}" = ckpts ]] || ln -s "$f" "$run/hy/"
    done
    ln -s "$HYROOT/ckpts/Qwen3-8B" "$run/hy/ckpts/Qwen3-8B"
    ln -s "$clip" "$run/hy/ckpts/clip-vit-large-patch14"
    cp "$src"/*.py "$src"/{env.sh,stage.sh,viewer.in.html} "$run/"
    (cd "$run" && bash stage.sh check)
    printf 'RUN=%s\n' "$run"
    ;;
  check|base|sweep|probe|score|publish)
    test -d "$src/hy/ckpts" || { echo 'Run inside a prepared run directory' >&2; exit 2; }
    source "$src/env.sh"
    case "$1" in
      check)
        "$V2P" -B "$D/common.py"
        "$V2P" -B - <<'PY'
import os, pathlib
from round5.loopback import verify_archive
from round8.pilot import roster
from round14.replay import load
from round11.binding import lock
assert verify_archive(pathlib.Path(os.environ['ORIG'])/'code')==72
assert load()[2]['N01'].shape==(20,201)
assert len(roster()[1])==2 and lock()['stage']=='b18'
assert (pathlib.Path(os.environ['HYROOT'])/'ckpts/clip-vit-large-patch14/vocab.json').is_file()
print("Frozen inputs OK")
PY
        ;;
      base)
        if ss -H -ltn 'sport = :18739' | grep -q .; then echo "18739 occupied" >&2; exit 1; fi
        "$V2P" -Bu "$D/base.py"
        ;;
      sweep) "$V2P" -Bu "$D/replay.py" ;;
      probe) "$V2P" -Bu "$D/probe.py" ;;
      score)
        "$V2P" -B "$D/score.py"
        "$V2P" -B "$D/probe_score.py"
        "$V2P" -B "$D/paired.py"
        ;;
      publish)
        # Only renders local files.
        "$V2P" -B "$D/publish.py"
        "$V2P" -B "$D/verify_release.py" "$D/release"
        ;;
    esac
    ;;
  *) echo 'stage.sh init|check|base|sweep|probe|score|publish' >&2; exit 2 ;;
esac
