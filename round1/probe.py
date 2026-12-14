"""Reproduce the isolated raw 201D probe from an offline licensed upstream Lite checkout."""
import argparse
import runpy
from pathlib import Path

import numpy as np
import torch
import yaml

from hymotion.utils.loaders import load_object
from .backends import WEIGHTS
from .codec import PARENTS, _fk, check, sha256

PROMPTS = ("turns around in a circle and walks to the right",
           "sits on the floor and waves the right hand",
           "walks forward and then turns to face the left", "bends down to touch the floor",
           "jumps and turns around", "stands still and nods the head",
           "lies on the floor and gets up", "walks and waves both hands overhead")


@torch.inference_mode()
def run(root, output):
    checkpoint = root/"latest.ckpt"
    check(sha256(checkpoint) == WEIGHTS["hy"] and torch.cuda.device_count() == 1,
          "use the specified Lite checkpoint and one offline GPU")
    check(not output.exists(), "use a fresh probe path")
    torch.set_num_threads(4)
    cfg = yaml.safe_load((root/"config.yml").read_text())
    pipe = load_object(cfg["train_pipeline"], cfg["train_pipeline_args"],
                       network_module=cfg["network_module"], network_module_args=cfg["network_module_args"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
    missing, unexpected = pipe.load_state_dict(state, strict=False)
    _fk.validate_checkpoint_keys(missing, unexpected)
    del state
    pipe.eval().requires_grad_(False).cuda()
    pipe.text_encoder = load_object(pipe._text_encoder_module, pipe._text_encoder_cfg)
    pipe.text_encoder.eval().requires_grad_(False).cuda()
    check(np.array_equal(pipe.body_model.parents.cpu().numpy()[:22], PARENTS), "wrong parents")
    rest = pipe.body_model.j_template.cpu().numpy()[:22]
    batching = runpy.run_path(str(Path(__file__).resolve().parents[1]/"serve"/"hymotion_batching.py"))
    batching["install_mesh_batching"](pipe.body_model, 120)
    pipe.validation_steps = 16
    latent = []
    for verb in PROMPTS:
        out = pipe.generate("A person "+verb+".", [100, 200, 300], 6, cfg_scale=5, length=180)
        latent.append(out["latent_denorm"].cpu().numpy())
    with output.open("xb") as f:
        np.savez(f, latent=np.concatenate(latent), rest=rest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    run(options.weights, options.output)
