"""Annotate coherent high-hand arcs inside complete, possibly multi-action source takes."""
import re

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from round1.codec import check, read_npz, sha256
from round3.protocol import PACK, load_json
from round7.bank import parts
from .scan import ARMS
from .curation import arms, runs, extent
from .sources import root


def spans(w, fore, crowd):
    # A continuous source annotation only. No waveform enters the network
    # except for measured, ordered local rotations at the original 30 Hz.
    high = (w[:, 1] > -.073) & (fore[:, 1] > -.016)
    for start, stop in runs(high, 4):
        if stop-start < 27:
            continue
        xs = gaussian_filter1d(w[start:stop, 0], 1.1)
        peaks = np.sort(np.r_[0, len(xs)-1,
                       find_peaks(xs, prominence=.075, distance=5)[0],
                       find_peaks(-xs, prominence=.075, distance=5)[0]])
        for first in range(len(peaks)-2):
            for end in range(first+2, min(first+10, len(peaks))):
                ix = peaks[first:end+1]
                if ix[-1]-ix[0] < 24 or ix[-1]-ix[0] > 161:
                    continue
                dx = np.diff(xs[ix])
                dist = np.abs(dx)
                gap = np.diff(ix)
                if np.any(dx[1:]*dx[:-1] >= 0) or dist.min() < .101 or gap.min() < 5 or gap.max() > 35:
                    continue
                if np.median(dist) < (.166 if crowd else .145) or np.median(gap) < 7.:
                    continue
                if crowd and len(ix) < 4 and dist.min() < .215:
                    continue
                a, b = start+int(ix[0]), start+int(ix[-1])+1
                u = w[a:b]
                if high[a:b].mean() < .9 or not .05 < np.median(u[:, 1]) < .442:
                    continue
                # Dominant lateral travel, excluding vertical pumps, torso rotation,
                # quick bounces and motion almost entirely along the view axis.
                vel = np.diff(u, axis=0)
                path = np.linalg.norm(vel, axis=1)
                speed = float(np.percentile(path, 95)*30.)
                share = float(np.sum(abs(vel[:, 0]))/max(path.sum(), 1.e-6))
                width = extent(u[:, 0])
                if share < (.61 if crowd else .55) or not .195 < width < .83 or speed > 3.62:
                    continue
                if dist.min() < .33*width or np.median(dist) < .56*width:
                    continue
                if np.sum(dist)/np.sum(abs(vel[:, 0])) < .838:
                    continue
                if crowd and np.std(u[:, 0]) < 1.04*max(np.std(u[:, 1]), np.std(u[:, 2])):
                    continue
                merit = min(b-a, 115)*.003 + share + min(.43, np.median(dist))
                obs = dict(width=width, sweep=float(np.median(dist)), half=float(np.median(gap)),
                           reversals=len(ix)-2, lateral_share=share, speed=speed)
                yield float(merit), a, b, obs


def collect(candidates):
    d = root()/"eligible"
    audit = load_json(d/"audit.json")
    data = np.load(PACK/"rest.npy", allow_pickle=False)
    options = []
    for i, row in enumerate(candidates):
        if "wave" not in row["hints"] or "file" not in audit["rows"][i] or row.get("unlabeled"):
            continue
        if row["db"] == "am":
            if not re.search(r"\bwav(?:e[sd]?|ing)\b|\bgreet|\bgoodbye\b", row["text"]):
                continue
            if re.search(r"throw|violin|baseball|bowls|wildly|arguing|jacks|strum|frustration|swat|piano|fight|scream|wipe|swim", row["text"]):
                continue
        file = d/("%05d.npz" % i)
        check(sha256(file) == audit["rows"][i]["sha256"], "wrong source")
        z = read_npz(file)
        wrists, fore, _ = arms(z["x"], parts(ARMS), data)
        for s in (0, 1):
            for merit, a, b, obs in spans(wrists[:, s], fore[:, s], "cheer" in row["subset"]):
                pad = max(12, (76-b+a+1)//2)
                start, end = max(0, a-pad), min(len(wrists), b+pad)
                if z["low"][start:end, s].any() or end-start < 60:
                    continue
                options.append(dict(key="wave_"+"lr"[s], index=i, group=row["group"], actor=row["actor"],
                                    db=row["db"], subset=row["subset"], core=[a, b], segment=[start, end],
                                    quality=obs, merit=round(merit, 6)))
    return options
