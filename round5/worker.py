"""Private, single-client f993bfa prefix benchmark worker over the stock NPZ bridge."""
import base64
import contextlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from round1.backends import WEIGHTS
from round1.codec import check, sha256
from .rig import rebase, STUDY, WOOD
from round4.baselines import datasets
from .graph import Compiled
from .origin import FloorTrace, anchored_translation
from .sample import parse


class Prefix:
    compiler = Compiled
    planner = staticmethod(parse)

    def __init__(self, rt, variant, history_origin=False):
        self.rt = rt
        cases, past = datasets()
        selected = []
        for prompt, n in (("express", 90), ("hold", 180), ("rise", 90), ("express", 180)):
            row = next(r for r in cases["primary"] if r["condition"] == prompt
                       and r["future_frames"] == n and r["seed"] == 37)
            selected.append(row)
        for i, row in enumerate(selected):
            c = past[row["prefix_id"]]
            info = self.planner(row["prompt"], c["joints"])
            features = rt.pipeline.encode_text({"text": [info[2]]})
            n, seed = row["future_frames"], row["seed"]+i
            if i == 0:
                self.engine = self.compiler(rt, variant, (c["hy"], info, features, n, seed))
            else:
                args, ctx = self.engine.inputs(features, c["hy"], info, n, seed)
                self.engine.verify_request(args, ctx, n, seed)
        self.trace = FloorTrace(rt.pipeline.body_model) if history_origin else None
        self.count = 0

    def generate(self, req, *, audit=False):
        from hymotion_export import export_chunk
        from hymotion_gpu_post import export_geometry
        eng, rt = self.engine, self.rt
        n, seed = int(req["num_frames"]), int(req["seed"])
        check(n in (90, 180) and req["sampling_steps"] == 16 and req["guidance_scale"] == 5.,
              "unexpected duration, steps or guidance")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        prefix = np.frombuffer(base64.b64decode(req["history"], validate=True), "<f4").reshape(20, 201)
        plan = eng.prepare_text(prefix, req["text"])
        motion = plan[2]
        # A stage change is a distinct command even for identical gesture words.
        order = getattr(plan, "order", 0)
        key = (order, motion) if order else motion
        hit = key in rt.cache
        if hit:
            hidden = rt.cache.pop(key)
        else:
            hidden = rt.pipeline.encode_text({"text": [motion]})
        rt.cache[key] = hidden
        if len(rt.cache) > rt.cache_capacity:
            rt.cache.popitem(last=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        args, ctx = eng.inputs(hidden, prefix.copy(), plan, n, seed)
        latent, calls = eng.run(args, ctx)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        # Run the real whole-clip mesh and GPU post stack. Keep its one global
        # floor displacement measurable, including its effect on the prefix seam.
        full = torch.cat((args[1], latent[:, :n]), 1)
        out = rt.pipeline.decode_motion_from_latent(full, should_apply_smooothing=True)
        rot = out["rot6d"][0, 20:].numpy()
        placement = {}
        if self.trace:
            check(not audit, "use the separate NPY replay for the history origin")
            xyz, placement = anchored_translation(out["transl"][0].numpy(), prefix,
                                                  eng.rig, eng.display, self.trace.take())
        else:
            xyz = out["transl"][0, 20:].numpy()
        geometry = export_geometry(rot, xyz, rt.rest, rt.parents, rt.device)
        original = rebase(prefix, eng.rig, eng.display)[1][-1]
        delta = np.linalg.norm(geometry[1][0]-original, axis=-1)
        meta = dict(seed=seed, sampling_steps=16, guidance_scale=5., model_forward_calls=calls,
                    text_cache_hit=hit, text_encode_s=t1-t0, inference_s=t2-t1, dtype="fp32",
                    experimental_gpu_post=True, torch_compile=True, response_cache=False,
                    graph_replays=calls, merged_projections=eng.n_folded, adapter=eng.delta,
                    prefix_frames=20, seam_root_m=float(delta[0]), seam_max_m=float(delta.max()),
                    intent=plan[1], generate_decode_s=time.perf_counter()-t1)
        meta.update(placement)
        chunk = export_chunk(rot, xyz, rt.rest, rt.parents, req["text"], meta, as_arrays=True,
                             precomputed_geometry=geometry)
        chunk.update(variant=eng.variant, native_rot6d=rot, continuation_supported=True,
                     source_metadata=dict(fps=30, pilot=True, history_frames=20, outputs_future_only=True,
                         skeleton="official HY fixed 52-joint rig; first 22 exported",
                         parents=rt.parents[:22].tolist(), rest_joints=eng.display.tolist(),
                         history_rig_sha256=STUDY, display_rig_sha256=WOOD,
                         rotation_6d_convention="first two columns interleaved"))
        meta["worker_total_s"] = time.perf_counter()-t0
        if audit:
            # Isolated worker RPC only. The timed endpoint never emits latent data.
            chunk["check_raw"] = out["latent_denorm"][0, 20:].numpy()
            chunk["check_prefix"] = out["transl"][0, :20].numpy()
        self.count += 1
        return chunk


def main(prefix_class=Prefix):
    folder = Path(os.environ["ORIG"])/"code/serve"
    sys.path.insert(0, str(folder))
    from hymotion_worker import Runtime, emit
    from hymotion_ipc import encode_packet
    variant = sys.argv[1]
    check(sys.argv[2:] in ([], ["--history-origin"]), "unexpected worker mode")
    check(sha256(Path(os.environ["HYMOTION_MODEL_DIR"])/"latest.ckpt") == WEIGHTS["hy"],
          "wrong runtime weights")
    with contextlib.redirect_stdout(sys.stderr):
        start = time.perf_counter()
        rt = Runtime()
        with torch.inference_mode():
            runtime = prefix_class(rt, variant, history_origin=len(sys.argv) == 3)
        eng = runtime.engine
        check(all(max(d["max_mm"] for k, d in v.items() if k != "seed") < 20.
                  for v in eng.guard), "unsafe graph parity drift")
    emit(dict(ready=True, fps=30, startup_s=time.perf_counter()-start, startup_geometry=rt.startup_geometry,
              profile_launches=eng.launches, probes=eng.guard, compile_s=eng.prep_s,
              device=torch.cuda.get_device_name(), memory_gib=torch.cuda.max_memory_allocated()/2**30))
    for line in sys.stdin:
        command = json.loads(line)
        check(command["op"] == "generate", "only accepts generate")
        with contextlib.redirect_stdout(sys.stderr), torch.inference_mode():
            result = runtime.generate(command["request"], audit=command.get("audit") is True)
        blob = encode_packet(result)
        sys.stdout.buffer.write(json.dumps({"npz_bytes": len(blob)}).encode()+b"\n"+blob)
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
