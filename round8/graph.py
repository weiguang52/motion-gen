"""Compile the original FP32 Lite model and append only the research flow."""
from pathlib import Path
import torch

from round1.codec import check,sha256
from round3.protocol import PACK
from round5.rig import validate
from round5.sample import verified
from round7.graph import NaturalGraph
from .field import Field


class Graph(NaturalGraph):
    separate_terminal = True

    def __init__(self, runtime, variant, case):
        check(not runtime.compiled and runtime.gpu_post and runtime.dtype == "fp32"
              and runtime.experiments.trim == "off" and runtime.experiments.precision == "strict"
              and torch.cuda.device_count() == 1, "noncanonical HY runtime")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.rt = runtime
        self.pipe = runtime.pipeline
        self.rig, self.display = validate(PACK, runtime)
        self.model = self.pipe.motion_transformer
        # Remove only the stock experiment counter wrapper in this disposable worker.
        # The numerical network below is the actual upstream forward method.
        self.model.forward = type(self.model).forward.__get__(self.model)
        self.mu = self.pipe.mean.flatten().float()
        std = self.pipe.std.flatten().float()
        self.enabled = std >= .001
        self.std = torch.where(self.enabled, std, 1.)
        self.out_std = torch.where(self.enabled, std, 0.)
        self.rest = torch.tensor(self.rig, device="cuda", dtype=torch.float32)
        path, info = verified("r5_4k")
        self.ad = Field(self.model,path,int(variant.removeprefix("r8_"))).cuda().eval()
        check([sha256(Path("stats")/name) for name in ("Mean.npy", "Std.npy")] == info["stats"],
              "wrong normalization")
        self.grid = torch.linspace(0, 1, 17, device="cuda")
        self.level = torch.zeros(1, device="cuda")
        self.variant, self.delta = variant, self.ad.record["sha256"]
        self.merged = False
        self.guard = []
        self.bake(case)
