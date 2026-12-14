"""Training-sentence development probes with the same held noise as R7."""
import argparse
from pathlib import Path
import torch
from round1.codec import sha256
from round3.protocol import write
from round7.probe import test
from round7.learn import SEEDS
from .learn import weights
from .data import root


def assess(model,info,stage):
    score=test(model)
    brief={k:r.get("exact",r["raw"]) for k,r in score["actions"].items()}
    print(stage,info["seed"],score["local_hits"],brief,score["clap"],score["over740"],flush=True)
    write(root()/stage/f"probe_{info['seed']}.json",
          dict(model=info["sha256"],results=score,source=sha256(Path(__file__))))


if __name__=="__main__":
    torch.set_num_threads(4)
    for seed in SEEDS:
        assess(*weights(seed,"cpu"),"calibrated")
