"""f993bfa private bridge. Accept 75-frame continuations without modifying frozen R5/6."""
import base64
import sys
import time

import numpy as np
import torch

from round1.codec import check
from round5.rig import rebase, STUDY, WOOD
from round5.worker import Prefix, main
from .graph import NaturalGraph
from round5.origin import translation_offset
from .field import parse


def anchored_translation(y, prefix, study, display, floor):
    check(len(y) in (95, 110, 200) and len(y) == len(floor) and floor.ndim == 1
          and np.isfinite(y).all() and np.isfinite(floor).all(), "missing per-frame floor")
    shift = translation_offset(y[:20], prefix, study, display)
    xyz = y[20:].copy()
    xyz[:, 1] -= shift
    # Values are for the actual display mesh after smoothing. They can be below
    # zero even if the four-joint ankle/foot diagnostic passes.
    minimum = floor-floor.min()-shift
    f = minimum[20:]
    meta = dict(history_origin=True, shift_m=shift, future_mesh_min_m=float(f.min()),
                past_mesh_min_m=float(minimum[:20].min()), mesh_low_1=int((f < -.01).sum()),
                mesh_low_5=int((f < -.05).sum()), mesh_low_10=int((f < -.10).sum()),
                mesh_median_m=float(np.median(f)))
    return xyz, meta


class Natural(Prefix):
    planner = staticmethod(parse)
    compiler = NaturalGraph

    def generate(self, req, *, audit=False):
        from hymotion_export import export_chunk
        from hymotion_gpu_post import export_geometry
        eng, rt = self.engine, self.rt
        n, seed = int(req["num_frames"]), int(req["seed"])
        check(n in (75, 90, 180) and req["sampling_steps"] == 16 and req["guidance_scale"] == 5.,
              "unexpected duration, steps or guidance")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        prefix = np.frombuffer(base64.b64decode(req["history"], validate=True), "<f4").reshape(20, 201)
        plan = eng.prepare_text(prefix, req["text"])
        motion = plan[2]
        key = (plan.order,motion) if getattr(plan,"order",0) else motion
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


if __name__ == "__main__":
    if sys.argv[1].startswith("r6_"):
        # Historical control, unchanged network. Only widen the timing checks
        # in this bridge for 75-frame requests. No staged inputs are generated.
        from round6.probe import PalmGraph
        from round6.text import parse as old_parse

        class Baseline(Natural):
            compiler = PalmGraph
            planner = staticmethod(old_parse)

        main(Baseline)
    else:
        main(Natural)
