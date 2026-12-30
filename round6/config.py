"""Paths for Round 6 are separate from every earlier experiment."""
import os
from pathlib import Path

from round1.codec import check, sha256
from round5.clean import project as parent

PARENT = "de593e303d2328a7f5f7299d778eb0011fe9e146db36cb30b22f345481705121"
SEEDS = (20261213, 20261214)
STEPS = 4000


def output():
    target = Path(os.environ["R"]).resolve()
    source = parent().resolve()
    check(target != source and target.parent == source.parent and
          target.name.startswith("round6_"), "use a separate round6_ directory alongside R5")
    return target


def code_id(*names):
    return {k: sha256(Path(__file__).with_name(k + ".py")) for k in names}
