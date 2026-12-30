"""Separate a redundant posture clause from motion, never substitute an action."""
import hashlib
import re

import numpy as np
from round3.intent import CHANGE, EXPRESS, QUIET, route

_STAY = (r"(?:is |remains? |stays? |keeps? )?(?:seated|sitting|sits?)"
         r"(?: cross[- ]legged)?(?: on (?:the )?(?:ground|floor))?")
_LEAD = re.compile(r"^((?:a |the )?(?:person|man|woman) )"+_STAY+r"(?:,? and |, )(.+)$", re.I)
_WHILE = re.compile(r"^(?:while |still )?"+_STAY+r",\s*((?:a |the )?(?:person|man|woman) .+)$", re.I)
_TAIL = re.compile(r"^(.+?)[, ]+while (?:remaining |staying )?"+_STAY+r"([.!?]?)$", re.I)
_PROTECTED = re.compile(r"\b(?:before|after|then|until|first|later|next|finally|once|twice|"
                        r"without|never|not|no longer|instead|except|avoid\w*|stop\w*|"
                        r"don['’]t|doesn['’]t|while standing|in order to|preparation)\b", re.I)
_STOP = re.compile(r"\b(?:stay|stays|remain|remains|sit|sits|is)\s+(?:completely )?still\b", re.I)
_NEGATED_UP = re.compile(r"\b(?:(?:does |do |should |must )?not|never|without|don['’]t|"
                         r"doesn['’]t|avoids?)\s+(?:(?:get|stand)(?:s|ting|ing)?(?: back)? up|"
                         r"ris(?:e|es|ing)|stand(?:s|ing)?)\b", re.I)
_POSITIVE_UP = re.compile(r"\b(?:stands?|gets?) (?:back )?up\b|\bris(?:e|es|ing)\b|"
                          r"\b(?:comes?|returns?) (?:back )?to (?:a )?standing\b|"
                          r"\bstands? (?:tall|upright|at attention)\b", re.I)
_STOPWORDS = set("a an the is person their her his they it with in on of to from and at out".split())
DIM = 768


def plan_text(text, seated):
    """Return (intent, verbatim motion text, allow a simple-phrase residual).

    Keep the original wording on negation, stages, ambiguous posture or release.
    No spelling of a motion or test label is required by the pose parser.
    """
    source = text.strip()
    if not source:
        raise ValueError("empty instruction")
    if not seated:
        return route(source, seated=False), source, False
    rest = _NEGATED_UP.sub(" ", source)
    kind = route(rest or " ", seated=True)
    if _POSITIVE_UP.search(rest) and not re.search(r"\b(prepar\w*|ready|before)\b", rest, re.I):
        kind = CHANGE
    if (kind == QUIET and not _STOP.search(rest) and re.search(r"\bstill (?:sitting|seated)\b", rest, re.I)
            and not re.search(r"\bmotionless|without moving|does not move\b", rest, re.I)):
        kind = EXPRESS
    if kind != EXPRESS or _PROTECTED.search(source):
        return kind, source, False
    motion = source
    match = _LEAD.fullmatch(source)
    if match:
        motion = match[1]+match[2]
    elif (match := _WHILE.fullmatch(source)):
        motion = match[1][0].upper()+match[1][1:]
    elif (match := _TAIL.fullmatch(source)):
        motion = match[1]+match[2]
    simple = not re.search(r"[,;:]|\b(?:while|but|simultaneously|followed by)\b", motion, re.I)
    return kind, motion, simple


def word_features(text):
    """Cheap train/inference lexical channel. No directional word list or prompt table."""
    a = np.zeros(DIM, np.float32)
    for word in re.findall("[a-z]+", text.lower()):
        if word in _STOPWORDS:
            continue
        word = word.removesuffix("s")
        for part in [word, word, word, *[word[i:i+3] for i in range(len(word)-2)]]:
            raw = hashlib.blake2s(part.encode(), digest_size=4).digest()
            idx = int.from_bytes(raw, "little")
            a[idx % DIM] += 1. if idx >> 31 else -1.
    return a/max(1., float(np.linalg.norm(a)))
