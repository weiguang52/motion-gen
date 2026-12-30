"""Isolated artifacts. Reuse the frozen histories and geometry from Round 12."""
from pathlib import Path
import os
from round1.codec import check, sha256
from round12.paths import root as prior, SEEDS, record
from round11.paths import root as floor_dir

BASELINE = "609550fedf29945d267f2bfbb80e03bbd369e417"
PARENT_RELEASE = "9495a54081f77892cdbfbc4d2d6a0a23056f72385e5831696897fc0224f80699"
ROLES = tuple("r13_"+str(s) for s in SEEDS)


def root():
    p = Path(os.environ["K13"]).resolve()
    check(p.parent == prior().parent and p.name.startswith("round13_") and p.is_dir(),
          "use an isolated Round 13 output")
    return p


def code(*parts):
    return {p: sha256(Path(__file__).with_name(p+".py")) for p in parts}


def folder(role, bucket="http"):
    check(role in ROLES and bucket in ("http", "restart", "pilot", "trials"), "unknown capture")
    return root()/bucket/role
