#!/usr/bin/env bash
set -eo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
root="${MOTION_ROOT:-$HOME/data/motion-gen}"
cd "$root"
source "${R13_ENV:-outputs/round14_natural_20261214/env.sh}"
export M O VP HYC CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1
cd "$M"
exec "$V2P" -Bu "$here/r13_http.py" "$@"
