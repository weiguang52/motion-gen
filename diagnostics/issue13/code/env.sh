set -eu
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${MOTION_GEN_ROOT:-$HOME/data/motion-gen}"
set +u
source outputs/round14_natural_20261214/env.sh
export M O VP ORIG HY HYC V2P PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 CUDA_VISIBLE_DEVICES=0
export D="$here"
unset R13_TRACE
export OLD="${PREVIOUS_WAVE_RUN:-}"
export HYROOT="$D/hy" TMPDIR="$D/tmp" MPLCONFIGDIR="$D/tmp/mpl" PYTHONPATH="$M"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 USE_HF_MODELS=0
cd "$M"
test "$(git rev-parse HEAD)" = c77c2a39f81efa7268caf18a783f95c94760f3d7
git diff --quiet HEAD -- round* serve
umask 077
