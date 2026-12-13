"""Narrow English continuation grammar. No sample IDs, test prompts or poses."""
from typing import NamedTuple
import re

from round3.intent import CHANGE, EXPRESS, QUIET
from round4.sample import state_and_route
from round5.text import plan_text

# A full ground-to-stand description in the approved training corpus.
STAND = "A person rises from the floor to stand upright."
STILL = "A person remains motionless in the same position."
_SUBJECT = r"(?:(?:(?:a|the) (?:person|man|woman)|they|he|she|please)\s+)?"
_UP = (r"(?:(?:stand|stands|standing|get|gets|getting)(?: back)? up|"
       r"ris(?:e|es|ing)(?: back)?(?: up)?|(?:get|gets|getting|ris(?:e|es|ing))"
       r" (?:back )?(?:on|to) (?:their|his|her|both) feet|"
       r"(?:return|returns|come|comes) (?:back )?to (?:a )?standing(?: position)?)")
_TAIL = (r"(?: (?:from (?:the )?(?:floor|ground)|from (?:a )?seated position))?"
         r"(?: (?:to|into) (?:a )?(?:stand(?:ing)?|an upright stance)(?: upright| position)?)?"
         r"(?:,? (?:and |then )?(?:stay|remain|stand|stays|remains|stands|keep|keeps)"
         r" (?:standing|upright|still|on (?:their|his|her) feet))?")
_UP_ONLY = re.compile(_SUBJECT + _UP + _TAIL, re.I)
_STILL_ONLY = re.compile(_SUBJECT + r"(?:does not|do not|don't|doesn't|never) " + _UP + _TAIL, re.I)
_EXCLUDE_UP = re.compile(r",? (?:without|but (?:does not|doesn't|never)|and (?:does not|doesn't|never)) "
                         + _UP + _TAIL + r"$", re.I)
_OTHER = re.compile(r",? (?:but )?not (?:the |their |his |her )?(left|right)(?: (hand|arm))?$", re.I)
_SIDES = re.compile(r"\b(left|right)\b", re.I)
_JOINT = re.compile(r"\b(hand|arm)\b", re.I)
_STOP = re.compile(r"\b(?:without|not|never|avoid\w*|unlike|prevent\w*|stop\w*|no|do(?:es)?n't|"
                   r"prep\w*|ready|might|try|tries|want\w*|later|until|before|after|then|"
                   r"next|once|twice|instead|either|both sides|or|while|walk\w*|run\w*|stand\w*|"
                   r"get\w* up|ris\w*|chair|stool)\b", re.I)
_SPLIT = re.compile(r",?\s+(?:and )?(?:then|after that|next)\s+", re.I)
_ACTION = re.compile(r"\b(?:wav\w+|nod\w*|shak\w*|clap\w*|spread\w*|open\w*|extend\w*|"
                     r"fold\w*|point\w*|shrug\w*)\b", re.I)


class Plan(NamedTuple):
    state: int
    kind: int
    text: str
    guide: bool
    order: int = 0

    @property
    def body(self):
        return STAND if self.order else self.text


def simple_clause(s):
    """Accept a positive gesture only. Preserve object, direction and possessive."""
    if not _ACTION.search(s) or _STOP.search(s) or re.search(r"[,;:]|\band\b", s, re.I):
        return None
    return "A person " + re.sub("^"+_SUBJECT, "", s, count=1, flags=re.I).strip() + "."


def instruction(text, state):
    kind, motion, enabled = plan_text(text, state == 2)
    legacy = Plan(state, kind, motion, enabled)
    if state != 2:
        return legacy
    s = " ".join(text.strip().rstrip(".!?").replace("’", "'").split())
    if _STILL_ONLY.fullmatch(s):
        return Plan(state, QUIET, STILL, False)
    if _UP_ONLY.fullmatch(s):
        # Retain complete grounded language. Resolve only underspecified releases.
        grounded = re.search(r"\b(?:floor|ground)\b", s, re.I)
        return Plan(state, CHANGE, text.strip() if grounded else STAND, False)
    pair = _SPLIT.split(s)
    if len(pair) == 2:
        for index in (0, 1):
            if _UP_ONLY.fullmatch(pair[index]):
                positive = re.sub(r" while standing$", "", pair[1-index], flags=re.I) if index == 0 else pair[0]
                phrase = simple_clause(positive)
                if phrase:
                    return Plan(state, CHANGE, phrase, True, -1 if index else 1)
        return legacy
    # Drop a negative modifier only when the positive arm is unambiguous
    # or when the observed floor state already enforces the no-rise modifier.
    positive = _EXCLUDE_UP.sub("", s)
    if positive != s:
        phrase = simple_clause(positive)
        if phrase:
            return Plan(state, EXPRESS, phrase, True)
    if m := _OTHER.search(s):
        positive = s[:m.start()]
        direction = _SIDES.findall(positive.lower())
        joints = _JOINT.findall(positive.lower())
        if (len(direction) == 1 and direction[0] != m[1].lower()
                and (m[2] is None or joints == [m[2].lower()])):
            phrase = simple_clause(positive)
            if phrase:
                return Plan(state, EXPRESS, phrase, True)
    return legacy


def parse(prompt, joints):
    return instruction(prompt, state_and_route(prompt, joints)[0])
