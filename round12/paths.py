"""Keep code, weights, historical results and the live service separate."""
import os
from pathlib import Path

from round1.codec import check, sha256
from round3.protocol import load_json, write
from round5.clean import digest
from round11.paths import root as previous

BASELINE = "ed9e5abfe7775f15b51031df549c7c93c6228c62"
SEEDS = (20261213, 20261214)
ROLES = tuple(f"{v}_{s}" for v in ("r6", "r11") for s in SEEDS)


def root():
    folder = Path(os.environ["K12"]).resolve()
    check(folder.name.startswith("round12_") and folder.is_dir()
          and folder.parent == previous().parent, "use a separate Round 12 directory")
    return folder


def record(path, obj, verify):
    if verify:
        check(load_json(path) == obj, "changed evidence: "+path.name)
    else:
        write(path, obj)


def code(*parts):
    return {n: sha256(Path(__file__).with_name(n+".py")) for n in parts}


def role_dir(role, restart=False):
    check(role in ROLES and (not restart or role.startswith("r11_")), "unknown variant")
    return root()/("restart" if restart else "http")/role
