"""Operator spelling fit and optional example-supervised arithmetic rule induction."""
import ast
import json
import operator
from pathlib import Path
import re
import sysconfig

import numpy as np

from .continual_methods import ROOT, encode

NAMES = ("add", "sub", "mul")
PRIMITIVES = (operator.add, operator.sub, operator.mul)


class Arithmetic:
    def __init__(self, examples=False):
        lib = Path(sysconfig.get_path("stdlib"))
        definitions = ast.parse((lib / "operator.py").read_text(encoding="utf8"))
        tokens, labels = [], []
        for fn in definitions.body:
            if isinstance(fn, ast.FunctionDef) and fn.name in NAMES:
                expr = fn.body[-1].value
                tokens.append(ast.unparse(expr).split()[1])
                labels.append(NAMES.index(fn.name))
        if len(tokens) != 3:
            raise ValueError("Expected the three binary definitions in operator.py")
        self.projection = np.random.default_rng(7).normal(0, .5, (96, 32))
        self.tokens = set(tokens)
        features = np.stack([encode(t, self.projection) for t in tokens])
        self.head = np.linalg.pinv(features) @ np.eye(3)[labels]
        self.decoder = None
        self.counts = []
        if examples:
            weights = []
            for name in ("add", "subtract", "multiply"):
                rows = set()
                for line in (lib / f"test/decimaltestdata/{name}.decTest").read_text().splitlines():
                    m = re.fullmatch(r"\S+\s+" + name + r"\s+'?(-?\d+)'?\s+'?(-?\d+)'?\s+->\s+'?(-?\d+)'?\s*", line, re.I)
                    if m:
                        row = tuple(map(int, m.groups()))
                        if max(map(abs, row)) <= 1000:
                            rows.add(row)
                design = [[1, a, b, a*b] for a,b,c in sorted(rows)]
                targets = [c for a,b,c in sorted(rows)]
                w, _, rank, _ = np.linalg.lstsq(design, targets, rcond=None)
                if rank != 4 or not np.allclose(np.asarray(design) @ w, targets):
                    raise ValueError(f"Insufficient or inconsistent evidence for {name}")
                weights.append(w)
                self.counts.append(len(rows))
            u, s, self.decoder = np.linalg.svd(weights, full_matrices=False)
            self.head = self.head @ (u*s)

    def vector(self, token):
        if token not in self.tokens:
            raise ValueError(f"Unsupported arithmetic spelling {token}")
        return tuple(encode(token, self.projection) @ self.head)

    def evaluate(self, z, a, b):
        if self.decoder is None:
            return PRIMITIVES[int(np.argmax(z))](a,b)
        weights = np.rint(np.array(z) @ self.decoder).astype(int)
        return sum(int(c)*v for c,v in zip(weights,(1,a,b,a*b)))


def endpoint_delta(form):
    text = (ROOT / "docs/weights.js").read_text()
    model = json.loads(text.split(" = ",1)[1].split(";",1)[0])
    x = np.array([float(i < len(form) and form[i] == c)
                  for i in range(model["width"]) for c in model["alphabet"]])
    for i, layer in enumerate(model["layers"]):
        x = np.array(layer["weight"]) @ x + layer["bias"]
        if i == 0:
            x = np.tanh(x)
    return int(np.rint((x @ model["directions"])[1]))
