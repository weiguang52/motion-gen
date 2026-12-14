"""Support grammar for a single requested continuation. No gesture labels."""
import re
from typing import NamedTuple

from round3.intent import CHANGE, EXPRESS, QUIET
from round6.text import _UP_ONLY, STILL
from round7.field import parse as prior

UNKNOWN, STAND, FLOOR = range(3)
STAY, DESCEND, ASCEND, FREE = range(4)


class Plan(NamedTuple):
    # First three fields keep the R7 worker contract.
    state: int
    kind: int
    text: str
    direction: int
    target: int
    redundant: bool = False


_OBJECT = re.compile(r"\b(?:chairs?|armchairs?|sofas?|settees?|bench(?:es)?|seat cushions?|stools?|couch(?:es)?|beds?|desks?)\b")
_DOWN = re.compile(r"\b(?:sit(?:s|ting)?(?: back)? down|sat down|sit(?:s|ting)?|sat|"
                   r"(?:get|gets|getting|become|becomes|remain|remains|stay|stays|keep|keeps) seated|"
                   r"(?:a )?(?:floor[- ]?)?seated (?:position|pose|posture|stance)|"
                   r"(?:is |while )?seated (?:on|at) (?:the )?(?:ground|floor)|floor seated)\b")
_UP = re.compile(r"\b(?:(?:stand|stands|standing|get|gets|getting)(?: back)? up|"
                 r"(?:rise|rises|rising|rose)(?: back)?(?: up)?|"
                 r"(?:come|comes|return|returns|move|moves) (?:back )?to (?:a )?standing|"
                 r"(?:stand|stands) from (?:a |the )?(?:floor|ground|sitting|seated)|"
                 r"(?:get|gets|getting) (?:back )?(?:on|to) (?:their|both|his|her) feet)\b")
_BLOCK = re.compile(r"\b(?:never|not|without|don't|doesn't|avoid\w*|stop\w*|before|"
                    r"(?:getting |gets? )?ready to|prepar\w*(?: for| to)?|about to|instead of)"
                    r"(?: (?:a|the|person|being|be|to|trying|try|actually|starting|going|getting|back|fully|ever)){0,5} $")
_SOURCE = re.compile(r"\b(?:from|out of|after|previously in) (?:a |the )?(?:floor )?$")
_COMPOUND = re.compile(r"\b(?:then|afterwards?|later|followed by|finally|next|before|after)\b")
_TURN = re.compile(r"\b(?:turn\w*|rotat\w*|pivot\w*|spin\w*|twist\w*|about-face|clockwise|"
                   r"counterclockwise|fac(?:e|es|ing) (?:a |the |to )?(?:new|different|left|right|back|opposite))\b")
_PLAIN = re.compile(r"(?:(?:the |a )?(?:person|man|woman|they|he|she|please) )?"
                    r"(?:(?:is |remains? |stays? )?seated|sit(?:s|ting)?(?: down)?|sat down|floor seated)"
                    r"(?: on (?:the )?(?:ground|floor))?(?: and (?:stays?|remains?) seated)?")


_PART = re.compile(r"\b(?:hand|arm|shoulder|finger|wrist|foot|feet|leg|knee|elbow|head)s?"
                   r"(?: (?:also|slowly|quickly|gradually|both)){0,2} $")


def positive(rx, s):
    for m in rx.finditer(s):
        left = s[:m.start()]
        if rx is _UP and _PART.search(left):
            continue
        if not _BLOCK.search(left) and not _SOURCE.search(left):
            return True
    return False


def keep_direction(plan):
    positive_text = re.sub(r"\b(?:avoid\w*|not|without|never) (?:turn|rotat|pivot|spin|twist)\w*",
                           "", plan.text.lower())
    return plan.direction in (DESCEND, ASCEND) and not _TURN.search(positive_text)


def parse(text, joints):
    old = prior(text, joints)
    here = old.state
    original = text.strip()
    s = " ".join(original.lower().replace("’", "'").replace("_", " ").rstrip(".!?").split())
    lower = positive(_DOWN, s)
    raise_up = positive(_UP, s)
    if (lower or raise_up) and _OBJECT.search(s):
        # Unsupported furniture must not be constrained as a floor transfer.
        return Plan(here, CHANGE, original, FREE, UNKNOWN)
    # An ambiguous multi-transition sentence must not become a hard hold or
    # an invented timetable. Keep the free policy for it.
    if lower and raise_up and (_COMPOUND.search(s) or here == STAND or
                               _UP.search(s).start() < _DOWN.search(s).start()):
        return Plan(here, CHANGE, original, FREE, UNKNOWN)
    if here == STAND:
        if lower:
            return Plan(STAND, CHANGE, original, DESCEND, FLOOR)
        if raise_up:
            quiet = bool(_UP_ONLY.fullmatch(s))
            return Plan(STAND, QUIET if quiet else EXPRESS, STILL if quiet else original,
                        STAY, STAND, True)
        if old.kind == CHANGE and (_UP.search(s) or _DOWN.search(s)):
            return Plan(STAND, EXPRESS, original, STAY, STAND)
    if here == FLOOR:
        if raise_up:
            return Plan(FLOOR, CHANGE, old.text if old.kind==CHANGE else original, ASCEND, STAND)
        if lower and not raise_up:
            quiet = bool(_PLAIN.fullmatch(s)) or old.kind == QUIET
            return Plan(FLOOR, QUIET if quiet else EXPRESS, STILL if quiet and old.kind != QUIET else old.text,
                        STAY, FLOOR, True)
        if not raise_up and old.kind == CHANGE and (_DOWN.search(s) or _UP.search(s)):
            return Plan(FLOOR, EXPRESS, original, STAY, FLOOR)
    if old.kind == CHANGE:
        return Plan(here, old.kind, old.text, FREE, UNKNOWN)
    return Plan(here, old.kind, old.text, STAY, here)
