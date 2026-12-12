"""Translate offline annotations (or text at serving time) into support intent."""
import re

GENERIC, EXPRESS, QUIET, CHANGE = range(4)
_LABEL = {
    "local": GENERIC, "replay": GENERIC, "standing": GENERIC,
    "express": EXPRESS, "floor": EXPRESS, "floor_seated": EXPRESS,
    "prepare_rise": EXPRESS, "low": EXPRESS,
    "quiet": QUIET, "hold": QUIET,
    "rise": CHANGE, "rising": CHANGE, "sit": CHANGE,
    "descending": CHANGE, "descend": CHANGE,
}
_UP = r"(?:(?:stand|stands|standing|stood|get|gets|getting|got)(?: back)? up|ris(?:e|es|ing)|rose|returns? to (?:a )?standing(?: position)?)"
_PREP = re.compile(r"\b(?:(?:in )?preparation (?:for|to)|prepar(?:e|es|ing) to|"
                   r"(?:gets? |getting )?ready to|without|does not|do not|don't|doesn't|before) "
                   r"(?:(?:try |trying )?to )?" + _UP + r"\b", re.I)
_SWITCH = re.compile(r"\b(?:" + _UP + r"|sit(?:s|ting)? (?:back )?down|sat down|"
                     r"stands? from|(?:walk|run|jump)(?:s|ing)? (?:away|forward|out))\b", re.I)
_STILL = re.compile(r"\b(still|motionless|without moving|holds? (?:the |their )?pose|does not move)\b", re.I)
_STAY = re.compile(r"\b(seated|sitting|remains? on the floor|stays? on the ground)\b", re.I)


def route(text, *, seated, phase=None):
    """An annotated stage describes this window, even if the caption mentions a later action."""
    if phase is not None:
        if phase not in _LABEL:
            raise ValueError("unknown phase")
        return _LABEL[phase]
    rest = _PREP.sub(" ", text)
    if _SWITCH.search(rest):
        return CHANGE
    if seated:
        return QUIET if _STILL.search(rest) else EXPRESS
    return EXPRESS if _STAY.search(rest) else GENERIC


def policy_index(intent):
    return (0, 1, 1, 2)[intent]
