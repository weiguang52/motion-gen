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


# Classify support changes, never gesture IDs, example sentences or amplitudes.
_TRAVEL = re.compile(
    r"\b(?:jump|leap|kick|crouch|march|walk|sprint|crawl|stomp|stamp|pivot|kneel|climb)"
    r"(?:s|ed|ing)?\b|\b(?:(?:hop|skip|(?:side)?step)(?:s|ping)?|run(?:s|ning)?|"
    r"jog(?:s|ging)?|squat(?:s|ting)?|(?:back)?pedal(?:s|ling|ing)?)\b|"
    r"\b(?:lung|strid|danc|shuffl|slid|skat)(?:es?|ing)\b|"
    r"\bbounc(?:es?|ing) (?:in place|up|on (?:the|their) (?:feet|toes|spot))\b")
_LEG = r"(?:legs?|knees?|feet|foot|thighs?|ankles?|heels?|toes?)"
_MOD = r"(?:(?:their|his|her|the|a|both|one|each|either|left|right|other|bent|straight|front|back|up|out) ){0,5}"
_LIMB = re.compile(
    r"\b(?:(?:lift|bend|swing|extend|stretch|pull|bring|draw|spread|cross|straighten|curl|flex|"
    r"tuck|roll|push|lower|retract|plant|sweep)(?:s|es|ing|ed)?|tap(?:s|ping)?|"
    r"(?:rais|mov|shak|rotat|plac)(?:e|es|ing|ed)) " + _MOD + _LEG + r"\b|"
    r"\b" + _LEG + r" (?:lift\w*|rais(?:e|es|ing)|ris(?:e|es|ing)|swing\w*|bend\w*|off (?:the )?(?:floor|ground))\b|"
    r"\b(?:on (?:just |only )?(?:one|a single|(?:(?:their|his|her|the) )?(?:left|right)) (?:leg|foot)|"
    r"single[- ]leg|one[- ]legged|both feet (?:leave|leaving) the (?:floor|ground)|high knees|"
    r"tiptoe\w*|weight shift\w*|shift\w* (?:their |the )?weight)\b")
_ROTATE_BODY = re.compile(
    r"\b(?:turn(?:s|ing|ed)?|rotat(?:e|es|ing)|spin(?:s|ning)?|twist(?:s|ing)?)"
    r"(?: (?:slowly|quickly|slightly|fully|the|their|his|her|whole|entire|full)){0,5}"
    r"(?: (?:body|around|backwards?|away|in place|in a circle|on the spot|"
    r"to (?:(?:the|their|his|her) )?(?:left|right|face)|left|right|"
    r"clockwise|counter[- ]?clockwise|by \d+|\d+)|(?=[.,!?;]|$))\b")
_LOCAL = r"(?:head|neck|hands?|wrists?|arms?|torso|shoulders?|eyes?|palms?|fingers?)"
_LOCAL_SUBJECT = re.compile(r"\b"+_LOCAL+r" (?:\w+ly )?$")
_LOCAL_OBJECT = re.compile(r" "+_MOD+_LOCAL+r"\b")
_ALTERNATION = re.compile(r"\b(?:in|by|take|takes|taking|took) $")
_NEGATIVE = re.compile(
    r"\b(?:no|not|without|never|avoid\w*|don't|doesn't|instead of|before|ready to|about to|prepar\w* to)"
    r"(?: (?:any|ever|actually|even|taking|a|an|single|small|also|\w+ly)){0,5} $")


def changes_support(s):
    for rule in (_TRAVEL, _LIMB, _ROTATE_BODY):
        for match in rule.finditer(s):
            left = s[:match.start()]
            if _NEGATIVE.search(left):
                continue
            if rule is _ROTATE_BODY:
                # An adverbial "in turn" or an arm rotation is not a heading change.
                if _ALTERNATION.search(left) or _LOCAL_SUBJECT.search(left):
                    continue
                if _LOCAL_OBJECT.match(s, match.end()):
                    continue
            if rule is _TRAVEL and _LOCAL_OBJECT.match(s, match.end()):
                continue
            return True
    return False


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
        # A squat may finish with a redundant "stand back up".
        if changes_support(s):
            return Plan(STAND, CHANGE, original, FREE, UNKNOWN)
        if raise_up:
            quiet = bool(_UP_ONLY.fullmatch(s))
            return Plan(STAND, QUIET if quiet else EXPRESS, STILL if quiet else original,
                        STAY, STAND, True)
        if old.kind == CHANGE and (_UP.search(s) or _DOWN.search(s) or _TRAVEL.search(s)):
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
