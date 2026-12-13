"""Bind frozen R10 choices and R9 surface geometry before capture."""
from pathlib import Path

from round1.codec import check, sha256
from round3.protocol import load_json
from round7.learn import SEEDS
from .clearance import Correction, identity
from .sources import root, eighth, ninth
from .learn import weights, recipe as training


def recipe():
    base = Path(__file__).resolve().parent
    paths = ("entry", "binding", "single", "worker", "bridge", "candidate", "pilot", "adapt_dev", "metrics",
             "dev", "dev_contact", "selection")
    return dict(training(), shape=identity(), **{k: sha256(base/(k+".py")) for k in paths})


def verified(seed, device="cpu"):
    check(seed in SEEDS, "unexpected variant")
    lock = load_json(root()/"selection.json")
    check(lock["code"] == recipe() and lock["approved_for_replay"] and
          lock["evidence"] == sha256(eighth()/"calibration.npz") and
          lock["previous"] == sha256(ninth()/"selection.json"), "selection drift")
    flow, record = weights(seed, device, lock["stage"])
    check(record["sha256"] == lock["models"][str(seed)], "stale adapter")
    return flow, record


def install(field, seed):
    field.flow, field.record = verified(seed, "cuda")
    field.fingers = Correction().cuda().eval()
    field.eval()
    return field.record["sha256"]
