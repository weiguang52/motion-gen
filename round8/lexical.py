"""Add term coverage for ambiguous neighbouring text embeddings.

Only the relative scores among observed phrases change. For unseen captions
the original sentence model remains active. No action inventory at inference.
"""
from collections import Counter
import re
import numpy as np

from round5.text import _STOPWORDS


def terms(sentence):
    return {w.removesuffix("s").removesuffix("ing").removesuffix("e")
            for w in re.findall("[a-z]+",sentence.lower()) if w not in _STOPWORDS}


class Lexicon:
    def __init__(self,captions):
        counts=Counter(t for c in captions for t in terms(c))
        self.idf={t:np.log1p(len(captions)/n)**2 for t,n in counts.items()}
        rows=list(map(terms,captions))
        self.masks={t:np.array([t in row for row in rows],np.float32)
                    for t in sorted(counts)}
        self.size=len(captions)

    def __call__(self,prompt):
        active=sorted(terms(prompt)&self.idf.keys())
        score=np.zeros(self.size,np.float32)
        total=0.
        for t in active:
            amount=self.idf[t]
            total+=amount
            score+=amount*self.masks[t]
        return score/max(total,1.)
