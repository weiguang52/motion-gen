"""Offline semantic calibration. No action names, example IDs or motion targets."""

import re
from functools import lru_cache

import numpy as np

_WORD = re.compile("[a-z]+")
_SPLIT = re.compile(
    r"\b(?:and\s+then|then|finally|afterwards?|subsequently|next|followed\s+by|at\s+the\s+end)\b"
    r"|[,;]\s*(?:and\s+)?(?=\w)"
)
_NEG = re.compile(
    r"\b(?:no|not|never|without|avoid\w*|instead|unless|before|except|cannot|"
    r"don['’]t|doesn['’]t|won['’]t|isn['’]t|shouldn['’]t)\b"
)
_END = re.compile(
    r"\b(?:lower(?:s|ing)?|relax(?:es|ing)?|drop(?:s|ping)?|releas(?:e|es|ing)|"
    r"(?:return(?:s|ing)?|bring(?:s|ing)?|put(?:s|ting)?|mov(?:e|es|ing))\b"
    r"[^,.;]{0,42}\b(?:down|rest|neutral|start|original|sides?|relaxed))\b"
)
_ONGOING = re.compile(
    r"\b(?:throughout|continuously|entire|constant(?:ly)?|nonstop|non-stop|until the end|without stopping)\b"
)
_COORD = re.compile(r"\b(?:and|while|then)\b|[,;.]")
_SKIP = frozenset(
    (
        "a an the this that someone somebody person man woman figure actor they he she "
        "his her their both is are please gently quickly slowly smoothly repeatedly "
        "first also now begins begin starts start keeps keep continues continue"
    ).split()
)


def stem(w):
    return w.removesuffix("s").removesuffix("ing").removesuffix("e")


def split_phase(text):
    """Only an affirmative final return triggers release. Abstain on scope ambiguity."""
    text = text.lower().strip(" \t.!?")
    if _NEG.search(text) or _ONGOING.search(text):
        return text, False
    for marker in reversed(list(_SPLIT.finditer(text))):
        lead = text[: marker.start()].strip(" ,;")
        tail = text[marker.end() :].strip(" ,;")
        if lead and tail:
            if _END.search(tail) and not re.search(
                r"\b(?:and|while|then|continue\w*|keep\w*|again)\b", tail
            ):
                return lead, True
            break
    return text, False


def heads(text):
    """Open-vocabulary syntactic heads, with no predefined action-to-class mapping."""
    result = []
    for clause in _COORD.split(text):
        for word in _WORD.findall(clause):
            if word not in _SKIP and not word.endswith("ly"):
                result.append(stem(word))
                break
    return result


class Index:
    """Recover coordinated predicate evidence only when the winner conflicts."""

    def __init__(self, captions, observed):
        self.rows = [(set(heads(s.lower())), set(_WORD.findall(s.lower()))) for s in captions]
        self.observed = np.asarray(observed, bool)
        self.lexicon = set().union(*(row[0] for i, row in enumerate(self.rows) if self.observed[i]))

    @lru_cache(256)
    def match(self, text):
        text = text.lower()
        lead, _ = split_phase(text)
        if _NEG.search(text):
            return None
        predicates = heads(lead)
        if (
            not predicates
            or (len(predicates) < 2 and not _ONGOING.search(text))
            or predicates[-1] not in self.lexicon
            or predicates[-1] in {"up", "down", "forth", "back", "out", "in", "left", "right"}
        ):
            return None
        side = {"left", "right"} & set(_WORD.findall(lead))
        if len(side) > 1:
            return None
        # A direction in the main clause must be present in the alternative.
        last = _COORD.split(lead)[-1]
        axes = {"forward", "forwards", "ahead", "backward", "backwards", "upward", "downward"} & set(
            _WORD.findall(last)
        )
        mask = np.array(
            [
                axes.issubset(words)
                and predicates[-1] in verbs
                and (not side or side == (words & {"left", "right"}))
                for verbs, words in self.rows
            ],
            dtype=bool,
        )
        mask &= self.observed
        return mask if mask.any() else None


def revise(weights, sim, compatible):
    """Select a compatible posterior only when the previous winner conflicts."""
    import torch

    aligned = weights * compatible
    mass = aligned.sum(-1, keepdim=True)
    valid = compatible.gather(1, weights.argmax(-1, keepdim=True))
    close = (
        sim.masked_fill(~compatible, -torch.inf).amax(-1, keepdim=True)
        >= sim.amax(-1, keepdim=True) - 0.15
    )
    change = ~valid & close & (mass >= 0.001)
    return torch.where(change, aligned / mass.clamp_min(1.0e-8), weights), change


def window(n, left=0.66, right=0.94):
    if not 1 < n <= 180 or not 0 < left < right <= 1:
        raise ValueError("invalid horizon or ramp")
    t = np.arange(180, dtype=np.float32) / (n - 1)
    a = np.clip((t - left) / (right - left), 0.0, 1.0)
    return (a * a * (3.0 - 2.0 * a)).reshape(1, 180, 1)


def explicit_axis(text):
    """Read the last event's motion axis; do not transfer a preparatory axis."""
    lead, _ = split_phase(text)
    if _NEG.search(text.lower()) or _ONGOING.search(text.lower()):
        return None
    words = _WORD.findall(_COORD.split(lead)[-1])
    axes = {
        "forward",
        "forwards",
        "ahead",
        "backward",
        "backwards",
        "upward",
        "upwards",
        "downward",
        "downwards",
    }
    found = {w.removesuffix("s") for w in words if w in axes}
    if len(found) == 1:
        return found.pop()
    return None


def axis_conflicts(captions):
    # "right arm" denotes anatomy. A direction in terminal position denotes a target.
    return np.array(
        [
            bool(re.search(r"\b(?:left|right|(?:either|both|the) sides?)\s*[.!?]*$", c.lower()))
            for c in captions
        ],
        bool,
    )


def simple_heads(captions):
    return np.array([len(heads(c.lower())) == 1 for c in captions], bool)


def timed_modifier(text):
    return bool(_ONGOING.search(text.lower()) or split_phase(text)[1])


def bilateral_conflicts(captions):
    return np.array([bool(re.search(r"\bboth\b", c.lower())) for c in captions], bool)


def unilateral(text):
    words = set(_WORD.findall(text.lower()))
    return "both" not in words and len(words & {"left", "right"}) == 1
