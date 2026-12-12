"""Optional history-coordinate export. Never re-ground an already observed prefix.

The stock upstream decoder uses one floor minimum across known and future frames.
Record its per-frame mesh minima to quantify the cost of retaining world height.
"""
import numpy as np

from round1.codec import check


def translation_offset(before, prefix, study, display):
    check(before.shape == (20, 3) and prefix.shape == (20, 201)
          and np.isfinite(before).all() and np.isfinite(prefix).all(), "bad translation")
    # The Savitzky-Golay smoother has 11 taps. All ten middle observations
    # in this difference use past frames only. The unknown common shift cancels.
    return float(np.median(before[5:15, 1]+(display[0, 1]-study[0, 1])-prefix[5:15, 1]))


def anchored_translation(y, prefix, study, display, floor):
    check(len(y) in (110, 200) and len(y) == len(floor) and floor.ndim == 1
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


class FloorTrace:
    """Observe upstream floor minima. Single request at a time, no model change."""
    def __init__(self, body):
        self.current = None
        existing = body.forward

        def trace(payload):
            data = existing(payload)
            check(self.current is None and data.get("floor_reduction_only") is True, "bad floor call")
            self.current = data["vertices"][:, 0, 1].detach()
            return data

        body.forward = trace

    def take(self):
        check(self.current is not None, "upstream floor was not evaluated")
        values = self.current.cpu().numpy()
        self.current = None
        return values
