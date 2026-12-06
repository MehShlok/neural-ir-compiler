"""Infer statement successors from lexical source features, with a static teacher for fitting."""
from dataclasses import dataclass
import re

import numpy as np
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class Line:
    kind: str
    depth: int
    text: str


def lex(source, language):
    """Retain logical lines, nesting depth and else markers; never match a jump target."""
    if language == "Java":
        source = re.sub(r"([{};])", r"\1\n", source)
    rows = []
    depth = 0
    margins = [0]
    for raw in source.splitlines():
        text = raw.strip()
        if not text:
            continue
        if language == "Python":
            col = len(raw) - len(raw.lstrip())
            if col > margins[-1]:
                margins.append(col)
            while col < margins[-1]:
                margins.pop()
            if col != margins[-1]:
                raise ValueError("Inconsistent indentation")
            depth = len(margins)-1
        elif text == "}":
            depth -= 1
            continue
        if re.match(r"if\b",text):
            kind = "if"
        elif re.match(r"while\b",text):
            kind = "while"
        elif re.match(r"else\b",text):
            kind = "else"
        elif text.startswith(("print(", "System.out.println(")):
            kind = "print"
        else:
            kind = "assign"
        rows.append(Line(kind, depth, text))
        if language == "Java" and text.endswith("{"):
            depth += 1
    rows.append(Line("halt",0,""))
    return rows


def candidate_features(rows, i, j, arm):
    src, dst = rows[i], rows[j]
    between = rows[min(i,j)+1:max(i,j)]
    # No feature contains a matched brace, parent, successor or execution result.
    minimum = min((r.depth for r in between),default=99)
    return [
        src.kind=="if", src.kind=="while", arm=="false", dst.kind=="while",
        np.sign(j-i), abs(j-i), j==i+1,
        np.sign(dst.depth-src.depth), dst.depth-src.depth,
        minimum<src.depth, minimum==src.depth, minimum<dst.depth, minimum==dst.depth,
        any(r.kind=="else" and r.depth==src.depth for r in between),
        any(r.kind=="else" and r.depth< src.depth for r in between),
        any(r.kind=="else" and r.depth==dst.depth for r in between),
        rows[j-1].kind=="else" if j else False,
        any(r.kind=="while" and r.depth==dst.depth for r in between),
    ]


def queries(rows):
    for i,row in enumerate(rows):
        if row.kind not in ("else","halt"):
            arms=("true","false") if row.kind in ("if","while") else ("next",)
            for arm in arms:
                yield i,arm


def choices(rows, i):
    return [j for j,row in enumerate(rows) if row.kind!="else" and i!=j]


class PathRanker:
    def __init__(self):
        self.tree = DecisionTreeClassifier(random_state=7, class_weight="balanced",min_samples_leaf=2)

    def fit(self, examples, lexical_only=False):
        x, y = [], []
        for src, graph in examples:
            rows = lex(src,"Python")
            for i,arm in queries(rows):
                candidates=choices(rows,i)
                target = next(j for j in candidates if j>i) if lexical_only else graph[i,arm]
                for j in candidates:
                    x.append(candidate_features(rows,i,j,arm))
                    y.append(j==target)
        self.tree.fit(x,y)
        return self

    def predict(self, rows):
        x, spans = [], []
        for i,arm in queries(rows):
            candidates=choices(rows,i)
            spans.append(((i,arm),candidates,len(x)))
            x.extend(candidate_features(rows,i,j,arm) for j in candidates)
        scores=self.tree.predict_proba(x)[:,1]
        return {query:max(enumerate(candidates),key=lambda p:(scores[start+p[0]],-abs(p[1]-query[0])))[1]
                for query,candidates,start in spans}
