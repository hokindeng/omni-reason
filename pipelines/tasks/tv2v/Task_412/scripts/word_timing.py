"""Deterministic GRID word alignment parsing."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Word:
    text: str
    start: int
    end: int

def parse_alignment(text: str, frames: int = 75):
    out=[]
    for line in text.splitlines():
        p=line.lstrip("\ufeff").split()
        if not p: continue
        if len(p) >= 3 and p[0].isdigit() and p[1].isdigit():
            start,end,word=int(p[0]),int(p[1])," ".join(p[2:])
        elif len(p) >= 3 and p[-2].isdigit() and p[-1].isdigit():
            word=" ".join(p[:-2]); start,end=int(p[-2]),int(p[-1])
        else: continue
        if not word or start < 0 or end <= start or end > frames:
            raise ValueError(f"invalid alignment: {line}")
        out.append(Word(word,start,end))
    if not out: raise ValueError("empty alignment")
    if any(a.end > b.start for a,b in zip(out,out[1:])):
        raise ValueError("overlapping alignment intervals")
    return tuple(out)

def active_word(words, frame):
    return next((w.text for w in words if w.start <= frame < w.end), "")



