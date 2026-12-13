"""Write exclusively to this experiment. Never change a previous lock."""
import os
from pathlib import Path

from round1.codec import check, sha256
from round10.sources import root as tenth, ninth, eighth
from round7.learn import SEEDS


def root():
    p = Path(os.environ["K11"]).resolve()
    check(p.parent == tenth().parent and p.name.startswith("round11_") and p.is_dir(),
          "expected the isolated Round 11 directory")
    return p


def code(*modules):
    return {k: sha256(Path(__file__).with_name(k+".py")) for k in modules}


def device():
    import torch
    check(os.environ["CUDA_VISIBLE_DEVICES"] == "1" and torch.cuda.device_count() == 1
          and "4090" in torch.cuda.get_device_name(), "research GPU only")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
