"""Check the paired training-side selection before binding a model to the private graph."""
from pathlib import Path
from round1.codec import check,sha256
from round3.protocol import load_json
from round7.learn import SEEDS
from .data import root,parent
from .resolve import weights
from .shape import Correction


def recipe():
    base=Path(__file__).resolve().parent
    return {k:sha256(base/(k+".py")) for k in (
        "entry","data","windows","cycles","train","guard","resolve","shape","binding",
        "worker","single","bridge","selection")}


def verified(seed,device="cpu"):
    check(seed in SEEDS,"unexpected variant")
    lock=load_json(root()/"selection.json")
    check(lock["code"]==recipe() and lock["approved_for_replay"] and
          lock["evidence"]==sha256(parent()/"calibration.npz"),"missing selection")
    flow,record=weights(seed,device,lock["stage"])
    check(record["sha256"]==lock["models"][str(seed)],"stale adapter")
    return flow,record


def install(field,seed):
    field.flow,field.record=verified(seed,"cuda")
    field.fingers=Correction().cuda().eval()
    field.eval()
    return field.record["sha256"]
